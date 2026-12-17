"""Tests for the CAMERA settings Tango device."""

import pytest
import tango


class TestCAMERAAttributes:
    """Attribute read/write round-trips and validation."""

    def test_defaults(self, camera_proxy):
        camera_proxy.exposure_time = 1e-3
        camera_proxy.imsize = 1024
        camera_proxy.readout_area = "Full"
        camera_proxy.camera_detector = "BM-Ceta"
        camera_proxy.frame_combining = 1
        camera_proxy.output_format = ".h5"

        assert camera_proxy.exposure_time == pytest.approx(1e-3)
        assert camera_proxy.imsize == 1024
        assert camera_proxy.readout_area == "Full"
        assert camera_proxy.camera_detector == "BM-Ceta"
        assert camera_proxy.frame_combining == 1
        assert camera_proxy.output_format == ".h5"

    def test_write_all_settings(self, camera_proxy):
        camera_proxy.exposure_time = 0.5
        camera_proxy.imsize = 2048
        camera_proxy.readout_area = "Half"
        camera_proxy.camera_detector = "EF-Ceta"
        camera_proxy.frame_combining = 6
        camera_proxy.output_format = ".tiff"

        assert camera_proxy.exposure_time == pytest.approx(0.5)
        assert camera_proxy.imsize == 2048
        assert camera_proxy.readout_area == "Half"
        assert camera_proxy.camera_detector == "EF-Ceta"
        assert camera_proxy.frame_combining == 6
        assert camera_proxy.output_format == ".tiff"
        camera_proxy.output_format = ".h5"

    def test_set_commands(self, camera_proxy):
        camera_proxy.set_imsize(512)
        camera_proxy.set_exposure_time(0.25)
        assert camera_proxy.imsize == 512
        assert camera_proxy.exposure_time == pytest.approx(0.25)

    @pytest.mark.parametrize("value", [0, -1])
    def test_rejects_invalid_imsize(self, camera_proxy, value):
        camera_proxy.imsize = 512
        with pytest.raises(tango.DevFailed):
            camera_proxy.set_imsize(value)
        with pytest.raises(tango.DevFailed):
            camera_proxy.imsize = value
        assert camera_proxy.imsize == 512

    @pytest.mark.parametrize("value", [0, -1, 1e-8, 11, float('nan'), float('inf')])
    def test_rejects_invalid_exposure_time(self, camera_proxy, value):
        camera_proxy.exposure_time = 0.25
        with pytest.raises(tango.DevFailed):
            camera_proxy.set_exposure_time(value)
        with pytest.raises(tango.DevFailed):
            camera_proxy.exposure_time = value
        assert camera_proxy.exposure_time == pytest.approx(0.25)

    @pytest.mark.parametrize("value", [1e-7, 10])
    def test_exposure_command_accepts_limits(self, camera_proxy, value):
        camera_proxy.set_exposure_time(value)
        assert camera_proxy.exposure_time == pytest.approx(value)

    @pytest.mark.parametrize(("command", "unit"), [
        ("set_imsize", "pixels"),
        ("set_exposure_time", "seconds"),
    ])
    def test_command_unit_metadata(self, camera_proxy, command, unit):
        assert unit in camera_proxy.command_query(command).in_type_desc

    @pytest.mark.parametrize(
        ("attribute", "value"),
        [
            ("readout_area", "Third"),
            ("camera_detector", "Unknown-Camera"),
            ("output_format", ".png"),
        ],
    )
    def test_rejects_unsupported_string_settings(
        self, camera_proxy, attribute, value
    ):
        with pytest.raises(tango.DevFailed):
            setattr(camera_proxy, attribute, value)


class TestCAMERAState:
    def test_initial_state_is_on(self, camera_proxy):
        assert camera_proxy.state() == tango.DevState.ON
