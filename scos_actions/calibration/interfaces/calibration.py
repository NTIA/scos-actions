import dataclasses
import json
import logging
from abc import abstractmethod
from pathlib import Path
from types import UnionType
from typing import Union, get_args, get_origin

from scos_actions.calibration.utils import (
    CalibrationParametersMissingException,
    filter_by_parameter,
)

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class Calibration:
    """
    Base class to handle calibrated gains, noise figures, compression points, and losses.
    The calibration_parameters defined the settings used to perform calibrations and the
    order in which calibrations may be accessed in the calibration_data dictionary.
    For example, if calibration_parameters where [frequency, sample_rate] then the
    calibration for a particular frequency and sample rate would be accessed in
    the calibration_data dictionary by the string value of the frequency and
    sample rate, like calibration_data["3555000000.0"]["14000000.0"]. The
    calibration_reference indicates the reference point for the calibration, e.d.,
    antenna terminal, or noise source output. The file_path determines where
    updates (if allowed) will be saved.
    """

    calibration_parameters: list[str]
    calibration_data: dict
    calibration_reference: str
    file_path: Path
    calibration_frequency_divisions: list[dict] = dataclasses.field(
        default_factory=list, kw_only=True
    )
    clock_rate_lookup_by_sample_rate: list[dict] = dataclasses.field(
        default_factory=list, kw_only=True
    )

    def __post_init__(self):
        self._validate_fields()
        # Convert key names in data to strings
        # This means that formatting will always match between
        # native types provided in Python and data loaded from JSON
        self.calibration_data = json.loads(json.dumps(self.calibration_data))

    def _validate_fields(self) -> None:
        """Loosely check that the input types are as expected."""
        for f_name, f_def in self.__dataclass_fields__.items():
            # Note that nested types are not checked: i.e., "list[str]"
            # will surely be a list, but may not be filled with strings.
            origin = get_origin(f_def.type)
            if origin in (Union, UnionType):
                f_type = tuple(get_origin(t) or t for t in get_args(f_def.type))
            else:
                f_type = origin or f_def.type
            actual_value = getattr(self, f_name)
            if not isinstance(actual_value, f_type):
                c_name = self.__class__.__name__
                actual_type = type(actual_value)
                raise TypeError(
                    f"{c_name} field {f_name} must be {f_def.type}, not {actual_type}"
                )

    def freq_to_compare(self, f):
        """Allow a frequency of type [float] to be compared with =="""
        f = int(round(f))
        return f

    def reshaped_calibration(
        self,
        calibration_data: dict,
        original_cal_params: list,
        reshaped_cal_params: list,
        other_cal_values: dict,
    ) -> dict:
        """Select fixed calibration axes and reorder the remaining axes."""
        original_params = set(original_cal_params)
        reshaped_params = set(reshaped_cal_params)
        fixed_params = original_params - reshaped_params

        if (
            len(original_params) != len(original_cal_params)
            or len(reshaped_params) != len(reshaped_cal_params)
            or not reshaped_params.issubset(original_params)
            or set(other_cal_values) != fixed_params
        ):
            raise ValueError(
                "Calibration parameters must be uniquely partitioned between "
                "reshaped axes and fixed parameter values."
            )

        if not original_cal_params:
            return calibration_data

        numeric_parameters = {"sample_rate", "frequency", "gain", "attenuation"}
        calibration_points = []

        def collect_points(data, parameter_index, parameter_values):
            if parameter_index == len(original_cal_params):
                calibration_points.append((parameter_values.copy(), data))
                return

            parameter = original_cal_params[parameter_index]
            if parameter in fixed_params:
                selected_data = filter_by_parameter(data, other_cal_values[parameter])
                collect_points(selected_data, parameter_index + 1, parameter_values)
                return

            if not isinstance(data, dict):
                raise ValueError(
                    "Calibration data does not match the specified parameter axes."
                )

            for key, value in data.items():
                if parameter in numeric_parameters:
                    try:
                        key = float(key)
                    except (TypeError, ValueError) as error:
                        raise ValueError(
                            f"Calibration key {key!r} for {parameter!r} "
                            "must be numeric."
                        ) from error
                parameter_values[parameter] = key
                collect_points(value, parameter_index + 1, parameter_values)
            parameter_values.pop(parameter, None)

        collect_points(calibration_data, 0, {})

        if not reshaped_cal_params:
            return calibration_points[0][1]

        reshaped_calibration_data = {}
        for parameter_values, calibration_point in calibration_points:
            reshaped_keys = [
                parameter_values[parameter] for parameter in reshaped_cal_params
            ]
            reshaped_branch = reshaped_calibration_data
            for key in reshaped_keys[:-1]:
                reshaped_branch = reshaped_branch.setdefault(key, {})
            leaf_key = reshaped_keys[-1]
            if leaf_key in reshaped_branch:
                raise ValueError(
                    "Reshaping calibration data produced duplicate parameter keys."
                )
            reshaped_branch[leaf_key] = calibration_point

        return reshaped_calibration_data

    def get_interpolated_calibration_dict(self, params: dict) -> dict:
        """Find the calibration points closest to the current frequency/gain."""

        # In action config yaml, 'gain' or 'attenuation'
        gain_or_attenuation_param_key = "gain" if "gain" in params else "attenuation"
        # In calibration json, 'gain' or 'attenuation'
        gain_or_attenuation_cal_key = "gain" if "gain" in self.calibration_parameters else "attenuation"

        # The following calibration parameters will be used to get interpolated calibration, are required
        reshape_cal_params = ["sample_rate", "frequency", gain_or_attenuation_cal_key]
        for k in reshape_cal_params:
            if k not in self.calibration_parameters:
                logger.warning("Requested {k} was not in calibration parameters!")
                return {}

        if gain_or_attenuation_param_key not in params:
            logger.warning("Requested gain/attenuation was not in action parameters!")
            return {}

        other_cal_params = [x for x in self.calibration_parameters if x not in reshape_cal_params]

        # Check that input includes all required calibration parameters
        if not set(params.keys()) >= set(other_cal_params):
            raise CalibrationParametersMissingException(
                params, self.calibration_parameters
            )

        other_cal_values = {k: params[k] for k in other_cal_params}
        reshaped_calibration_data = self.reshaped_calibration(
            self.calibration_data, self.calibration_parameters, reshape_cal_params, other_cal_values)

        gain = params[gain_or_attenuation_param_key]
        sample_rate = params.get("sample_rate", 0)
        lo_frequency = params["frequency"]

        # Check if the sample rate was calibrated
        sr = self.freq_to_compare(sample_rate)
        if "sample_rate" not in self.calibration_parameters:
            reshaped_calibration_data = {sr: reshaped_calibration_data}
        srs = sorted(reshaped_calibration_data.keys())
        if sr not in srs:
            logger.warning("Requested sample rate was not calibrated!")
            logger.warning("Assuming default sample rate:")
            logger.warning("    Requested sample rate: {}".format(sr))
            logger.warning("    Assumed sample rate:   {}".format(srs[0]))
            sr = srs[0]

        # Get the nearest calibrated frequency and its index
        f = lo_frequency
        fs = sorted(reshaped_calibration_data[sr].keys())
        f_i = -1
        bypass_freq_interpolation = True
        if f < fs[0]:  # Frequency below calibrated range
            f_i = 0
            logger.warning("Tuned frequency is below calibrated range!")
            logger.warning("Assuming lowest frequency:")
            logger.warning("    Tuned frequency:   {}".format(f))
            logger.warning("    Assumed frequency: {}".format(fs[f_i]))
        elif f > fs[-1]:  # Frequency above calibrated range
            f_i = len(fs) - 1
            logger.warning("Tuned frequency is above calibrated range!")
            logger.warning("Assuming highest frequency:")
            logger.warning("    Tuned frequency:   {}".format(f))
            logger.warning("    Assumed frequency: {}".format(fs[f_i]))
        else:
            # Ensure we use frequency interpolation
            bypass_freq_interpolation = False
            # Check if we are within a frequency division
            for div in self.calibration_frequency_divisions:
                if f > div["lower_bound"] and f < div["upper_bound"]:
                    logger.warning("Tuned frequency within a division!")
                    logger.warning("Assuming frequency at lower bound:")
                    logger.warning("    Tuned frequency:   {}".format(f))
                    logger.warning(
                        "    Lower bound:       {}".format(div["lower_bound"])
                    )
                    logger.warning(
                        "    Upper bound:       {}".format(div["upper_bound"])
                    )
                    logger.warning(
                        "    Assumed frequency: {}".format(div["lower_bound"])
                    )
                    f = div[
                        "lower_bound"
                    ]  # Interpolation will force this point; no interpolation error
            # Determine the index associated with the closest frequency less than or equal to f
            for i in range(len(fs) - 1):
                f_i = i
                # If the next frequency is larger, we're done
                if fs[i + 1] > f:
                    break

        # Get the nearest calibrated gain and its index
        g = gain
        gs = sorted(reshaped_calibration_data[sr][fs[f_i]].keys())
        g_i = -1
        g_fudge = 0
        bypass_gain_interpolation = True
        if g < gs[0]:  # Gain below calibrated range
            g_i = 0
            g_fudge = g - gs[0]
            logger.warning("Current gain is below calibrated range!")
            logger.warning("Assuming lowest gain and extending:")
            logger.warning("    Current gain: {}".format(g))
            logger.warning("    Assumed gain: {}".format(gs[0]))
            logger.warning("    Fudge factor: {}".format(g_fudge))
        elif g > gs[-1]:  # Gain above calibrated range
            g_i = len(gs) - 1
            g_fudge = g - gs[-1]
            logger.warning("Current gain is above calibrated range!")
            logger.warning("Assuming lowest gain and extending:")
            logger.warning("    Current gain: {}".format(g))
            logger.warning("    Assumed gain: {}".format(gs[-1]))
            logger.warning("    Fudge factor: {}".format(g_fudge))
        else:
            # Ensure we use gain interpolation
            bypass_gain_interpolation = False
            # Determine the index associated with the closest gain less than or equal to g
            for i in range(len(gs) - 1):
                g_i = i
                # If the next gain is larger, we're done
                if gs[i + 1] > g:
                    break

        # Get the list of calibration factors
        calibration_factors = reshaped_calibration_data[sr][fs[f_i]][gs[g_i]].keys()

        # Interpolate as needed for each calibration point
        interpolated_calibration = {}
        for cal_factor in calibration_factors:
            if bypass_gain_interpolation and bypass_freq_interpolation:
                factor = reshaped_calibration_data[sr][fs[f_i]][gs[g_i]][cal_factor]
            elif bypass_freq_interpolation:
                factor = self.interpolate_1d(
                    g,
                    gs[g_i],
                    gs[g_i + 1],
                    reshaped_calibration_data[sr][fs[f_i]][gs[g_i]][cal_factor],
                    reshaped_calibration_data[sr][fs[f_i]][gs[g_i + 1]][cal_factor],
                )
            elif bypass_gain_interpolation:
                factor = self.interpolate_1d(
                    f,
                    fs[f_i],
                    fs[f_i + 1],
                    reshaped_calibration_data[sr][fs[f_i]][gs[g_i]][cal_factor],
                    reshaped_calibration_data[sr][fs[f_i + 1]][gs[g_i]][cal_factor],
                )
            else:
                factor = self.interpolate_2d(
                    f,
                    g,
                    fs[f_i],
                    fs[f_i + 1],
                    gs[g_i],
                    gs[g_i + 1],
                    reshaped_calibration_data[sr][fs[f_i]][gs[g_i]][cal_factor],
                    reshaped_calibration_data[sr][fs[f_i + 1]][gs[g_i]][cal_factor],
                    reshaped_calibration_data[sr][fs[f_i]][gs[g_i + 1]][cal_factor],
                    reshaped_calibration_data[sr][fs[f_i + 1]][gs[g_i + 1]][cal_factor],
                )

            # Apply the gain fudge factor based off the calibration type
            if "gain" in cal_factor:
                factor += g_fudge
            if "noise_figure" in cal_factor:
                factor -= g_fudge
            if "compression" in cal_factor:
                factor -= g_fudge

            # Add the calibration factor to the interpolated list
            interpolated_calibration[cal_factor] = factor

        # Return the interpolated calibration factors
        return interpolated_calibration

    def interpolate_1d(self, x, x1, x2, y1, y2):
        """Interpolate between points in one dimension."""
        return y1 * (x2 - x) / (x2 - x1) + y2 * (x - x1) / (x2 - x1)

    def interpolate_2d(self, x, y, x1, x2, y1, y2, z11, z21, z12, z22):
        """Interpolate between points in two dimensions."""
        z_y1 = self.interpolate_1d(x, x1, x2, z11, z21)
        z_y2 = self.interpolate_1d(x, x1, x2, z12, z22)
        return self.interpolate_1d(y, y1, y2, z_y1, z_y2)

    def get_calibration_dict(self, params: dict, allowable_calibration_interpolation: bool) -> dict:
        """
        Get calibration data entry at the specified parameter values.

        :param params: Parameters used for calibration. This must include
            entries for all of the ``Calibration.calibration_parameters``
            Example: ``{"sample_rate": 14000000.0, "attenuation": 10.0}``
        :return: The calibration data corresponding to the input parameter values.
        """

        if allowable_calibration_interpolation:
            interpolated_calibration = self.get_interpolated_calibration_dict(params)
            return interpolated_calibration

        # Check that input includes all required calibration parameters
        if not set(params.keys()) >= set(self.calibration_parameters):
            raise CalibrationParametersMissingException(
                params, self.calibration_parameters
            )
        cal_data = self.calibration_data
        for p_name in self.calibration_parameters:
            p_value = params[p_name]
            logger.debug(f"Looking up calibration data at {p_name}={p_value}")
            cal_data = filter_by_parameter(cal_data, p_value)

        logger.debug(f"Got calibration data: {cal_data}")

        return cal_data

    @abstractmethod
    def update(self):
        """Update the calibration data"""
        raise NotImplementedError

    @classmethod
    def from_json(cls, fname: Path):
        """
        Load a calibration from a JSON file.

        The JSON file must contain top-level fields
        with names identical to the dataclass fields for
        the class being constructed.

        :param fname: The ``Path`` to the JSON calibration file.
        :raises Exception: If the provided file does not include
            the required keys.
        :return: The ``Calibration`` object generated from the file.
        """
        with open(fname) as file:
            calibration = json.load(file)
        cal_file_keys = set(calibration.keys())

        # Check that only the required fields are in the dict
        required_keys = {
            f.name
            for f in dataclasses.fields(cls)
            if f.default is dataclasses.MISSING
            and f.default_factory is dataclasses.MISSING
        }
        required_keys -= {"file_path"}  # not required in JSON
        if cal_file_keys == required_keys:
            pass
        elif cal_file_keys >= required_keys:
            extra_keys = cal_file_keys - required_keys
            logger.warning(
                f"Loaded calibration file contains fields which will be ignored: {extra_keys}"
            )
            for k in extra_keys:
                calibration.pop(k, None)
        else:
            raise Exception(
                "Loaded calibration dictionary is missing required fields.\n"
                + f"Existing fields: {cal_file_keys}\n"
                + f"Required fields: {required_keys}\n"
                + f"Missing fields: {required_keys - cal_file_keys}"
            )

        # Create and return the Calibration object
        return cls(file_path=fname, **calibration)

    def to_json(self) -> None:
        """
        Save the calibration to a JSON file.

        The JSON file will be located at ``self.file_path`` and will
        contain a copy of ``self.__dict__``, except for the ``file_path``
        key/value pair. This includes all dataclass fields, with their
        parameter names as JSON key names.
        """
        dict_to_json = self.__dict__.copy()
        # Remove keys which should not save to JSON
        dict_to_json.pop("file_path", None)
        with open(self.file_path, "w") as outfile:
            outfile.write(json.dumps(dict_to_json))
        logger.debug("Finished updating calibration file.")
