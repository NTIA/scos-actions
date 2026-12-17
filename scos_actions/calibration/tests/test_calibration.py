"""Test the Calibration base dataclass."""

import dataclasses
import json
from pathlib import Path

import pytest

from scos_actions.calibration.interfaces.calibration import Calibration
from scos_actions.calibration.sensor_calibration import SensorCalibration
from scos_actions.calibration.tests.utils import recursive_check_keys


class TestBaseCalibration:
    @pytest.fixture(autouse=True)
    def setup_calibration_file(self, tmp_path: Path):
        """Create a dummy calibration file in the pytest temp directory."""
        # Create some dummy calibration data
        self.cal_params = ["frequency", "gain"]
        self.frequencies = [3555e6, 3565e6, 3575e6]
        self.gains = [10.0, 20.0, 30.0]
        cal_data = {}
        for frequency in self.frequencies:
            cal_data[frequency] = {}
            for gain in self.gains:
                cal_data[frequency][gain] = {
                    "gain": gain * 1.1,
                    "noise_figure": gain / 5.0,
                    "1dB_compression_point": -50 + gain,
                }
        self.cal_data = cal_data
        self.dummy_file_path = tmp_path / "dummy_cal.json"
        self.dummy_default_file_path = tmp_path / "dummy_default_cal.json"

        self.sample_cal = Calibration(
            calibration_parameters=self.cal_params,
            calibration_data=self.cal_data,
            calibration_reference="testing",
            file_path=self.dummy_file_path,
        )

        self.sample_default_cal = Calibration(
            calibration_parameters=self.cal_params,
            calibration_data=self.cal_data,
            calibration_reference="testing",
            file_path=self.dummy_default_file_path,
        )

    def test_calibration_data_key_name_conversion(self):
        """On post-init, all calibration_data key names should be converted to strings."""
        recursive_check_keys(self.sample_cal.calibration_data)
        recursive_check_keys(self.sample_default_cal.calibration_data)

    def test_calibration_dataclass_fields(self):
        """Check that the dataclass is set up as expected."""
        fields = {f.name: f.type for f in dataclasses.fields(Calibration)}
        # Note: does not check field order
        assert fields == {
            "calibration_parameters": list[str],
            "calibration_reference": str,
            "calibration_data": dict,
            "file_path": Path,
            "calibration_frequency_divisions": list[dict],
            "clock_rate_lookup_by_sample_rate": list[dict],
        }, "Calibration class fields have changed"

    def test_field_validator(self):
        """Check that the input field type validator works."""
        with pytest.raises(TypeError):
            _ = Calibration([], {}, "", False, False)
        with pytest.raises(TypeError):
            _ = Calibration([], {}, "", 100, Path(""))
        with pytest.raises(TypeError):
            _ = Calibration([], {}, 5, False, Path(""))
        with pytest.raises(TypeError):
            _ = Calibration([], [10, 20], "", False, Path(""))
        with pytest.raises(TypeError):
            _ = Calibration({"test": 1}, {}, "", False, Path(""))

    def test_get_calibration_dict(self):
        """Check the get_calibration_dict method with all dummy data."""
        for f in self.frequencies:
            for g in self.gains:
                assert json.loads(
                    json.dumps(self.cal_data[f][g])
                ) == self.sample_cal.get_calibration_dict(
                    {"frequency": f, "gain": g}, False
                )

    def test_reshaped_calibration_reorders_parameter_axes(self):
        calibration_data = {
            "200.0": {
                "100.0": {"10.0": {"gain": 1.0}},
                "200.0": {"10.0": {"gain": 2.0}},
            }
        }

        reshaped = self.sample_cal.reshaped_calibration(
            calibration_data,
            ["frequency", "sample_rate", "gain"],
            ["sample_rate", "frequency", "gain"],
            {},
        )

        assert reshaped == {
            100.0: {200.0: {10.0: {"gain": 1.0}}},
            200.0: {200.0: {10.0: {"gain": 2.0}}},
        }

    def test_reshaped_calibration_requires_same_parameter_axes(self):
        with pytest.raises(ValueError, match="uniquely partitioned"):
            self.sample_cal.reshaped_calibration(
                self.cal_data,
                ["frequency", "gain"],
                ["sample_rate", "frequency", "gain"],
                {},
            )

    def test_reshaped_calibration_selects_fixed_parameter_value(self):
        calibration_data = {
            "antenna1": {"200.0": {"100.0": {"10.0": {"gain": 1.0}}}},
            "antenna2": {"200.0": {"100.0": {"10.0": {"gain": 2.0}}}},
        }

        reshaped = self.sample_cal.reshaped_calibration(
            calibration_data,
            ["rf_path", "frequency", "sample_rate", "gain"],
            ["sample_rate", "frequency", "gain"],
            {"rf_path": "antenna2"},
        )

        assert reshaped == {100.0: {200.0: {10.0: {"gain": 2.0}}}}

    def test_interpolation_uses_reshaped_parameter_axes(self):
        calibration_data = {
            "200.0": {
                "100.0": {
                    "10.0": {"noise_figure": 0.0, "gain": 0.0},
                    "20.0": {"noise_figure": 10.0, "gain": 10.0},
                }
            },
            "300.0": {
                "100.0": {
                    "10.0": {"noise_figure": 10.0, "gain": 10.0},
                    "20.0": {"noise_figure": 20.0, "gain": 20.0},
                }
            }
        }
        calibration = Calibration(
            calibration_parameters=["frequency", "sample_rate", "gain"],
            calibration_data=calibration_data,
            calibration_reference="testing",
            file_path=self.dummy_file_path,
        )

        interpolated = calibration.get_interpolated_calibration_dict(
            {"sample_rate": 100.0, "frequency": 250.0, "gain": 15.0}
        )

        assert interpolated == {"noise_figure": 10.0, "gain": 10.0}

    def test_get_calibration_dict_uses_interpolation_flag(self):
        calibration = Calibration(
            calibration_parameters=["sample_rate", "frequency", "gain"],
            calibration_data={
                100.0: {
                    200.0: {
                        10.0: {"gain": 1.0, "noise_figure": 0.0},
                        20.0: {"gain": 11.0, "noise_figure": 10.0},
                    },
                    300.0: {
                        10.0: {"gain": 11.0, "noise_figure": 10.0},
                        20.0: {"gain": 21.0, "noise_figure": 20.0},
                    },
                }
            },
            calibration_reference="testing",
            file_path=self.dummy_file_path,
        )
        exact_params = {"sample_rate": 100.0, "frequency": 200.0, "gain": 10.0}
        interpolated_params = {
            "sample_rate": 100.0,
            "frequency": 250.0,
            "gain": 15.0,
        }

        assert calibration.get_calibration_dict(exact_params, False) == {
            "gain": 1.0,
            "noise_figure": 0.0,
        }
        assert calibration.get_calibration_dict(interpolated_params, True) == {
            "gain": 11.0,
            "noise_figure": 10.0,
        }

    def test_to_and_from_json(self, tmp_path: Path):
        """Test the ``from_json`` factory method."""
        # First save the calibration data to temporary files
        self.sample_cal.to_json()
        self.sample_default_cal.to_json()
        # Then load and compare
        assert self.sample_cal == Calibration.from_json(self.dummy_file_path)
        assert self.sample_default_cal == Calibration.from_json(
            self.dummy_default_file_path
        )

        # from_json should ignore extra keys in the loaded file, but not fail
        # Test this by trying to load a SensorCalibration as a Calibration
        sensor_cal = SensorCalibration(
            self.sample_cal.calibration_parameters,
            self.sample_cal.calibration_data,
            "testing",
            tmp_path / "testing.json",
            "dt_str",
            "uid",
        )
        sensor_cal.to_json()
        loaded_cal = Calibration.from_json(tmp_path / "testing.json")
        loaded_cal.file_path = self.sample_cal.file_path  # Force these to be the same
        assert loaded_cal == self.sample_cal

        # from_json should fail if required fields are missing
        # Create an incorrect JSON file
        almost_a_cal = {"calibration_parameters": []}
        with open(tmp_path / "almost_a_cal.json", "w") as outfile:
            outfile.write(json.dumps(almost_a_cal))
        with pytest.raises(Exception):
            almost = Calibration.from_json(tmp_path / "almost_a_cal.json")

    def test_update_not_implemented(self):
        """Ensure the update abstract method is not implemented in the base class"""
        with pytest.raises(NotImplementedError):
            self.sample_cal.update()
