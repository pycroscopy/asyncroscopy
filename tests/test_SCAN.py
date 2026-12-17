"""
Tests for the SCAN hardware Tango device.

Runs against a real DeviceTestContext — exercises actual Tango
attribute machinery, not mocks.
"""

import pytest
import tango


class TestSCANAttributes:
    """Attribute read/write round-trips."""

    def test_default_dwell_time(self, scan_proxy):
        assert scan_proxy.dwell_time == pytest.approx(1e-6)

    def test_write_dwell_time(self, scan_proxy):
        scan_proxy.dwell_time = 5e-6
        assert scan_proxy.dwell_time == pytest.approx(5e-6)

    def test_default_imsize(self, scan_proxy):
        assert scan_proxy.imsize == 512

    def test_write_imsize(self, scan_proxy):
        scan_proxy.imsize = 256
        assert scan_proxy.imsize == 256

    def test_set_imsize_command(self, scan_proxy):
        scan_proxy.set_imsize(128)
        assert scan_proxy.imsize == 128
        assert scan_proxy.get_imsize() == 128

    @pytest.mark.parametrize("value", [0, -1, -5])
    def test_rejects_invalid_imsize(self, scan_proxy, value):
        scan_proxy.imsize = 128
        with pytest.raises(tango.DevFailed):
            scan_proxy.set_imsize(value)
        with pytest.raises(tango.DevFailed):
            scan_proxy.imsize = value
        assert scan_proxy.imsize == 128

    @pytest.mark.parametrize(("command", "direction", "unit"), [
        ("set_imsize", "in_type_desc", "pixels"),
        ("set_dwell_time", "in_type_desc", "seconds"),
        ("get_dwell_time", "out_type_desc", "seconds"),
    ])
    def test_command_unit_metadata(self, scan_proxy, command, direction, unit):
        assert unit in getattr(scan_proxy.command_query(command), direction)

    @pytest.mark.parametrize(("command", "direction"), [
        ("set_eds_exposure_time", "in_type_desc"),
        ("get_eds_exposure_time", "out_type_desc"),
    ])
    def test_eds_command_unit_metadata(self, eds_proxy, command, direction):
        assert "seconds" in getattr(eds_proxy.command_query(command), direction)


class TestSCANState:
    """Device state checks."""

    def test_initial_state_is_on(self, scan_proxy):
        import tango
        assert scan_proxy.state() == tango.DevState.ON
