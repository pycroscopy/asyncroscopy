import json
import types

import pytest
import tango

from asyncroscopy.instruments.electron_microscope.auto_script import AutoScriptMicroscope, ApplicationServerException
from asyncroscopy.instruments.electron_microscope.digital_twin import DigitalTwin
from asyncroscopy.instruments.electron_microscope.electron_microscope import ElectronMicroscope


class Steps:
    def __init__(self, nominals):
        self.available_values = [types.SimpleNamespace(nominal=n) for n in nominals]
        self.value = self.available_values[-1] if self.available_values else None


def driver(optics, camera_sizes=()):
    camera = types.SimpleNamespace(
        get_supported_image_sizes=lambda: [types.SimpleNamespace(size=s, fixed_readout_area=a) for a, s in camera_sizes]
    )
    microscope = AutoScriptMicroscope.__new__(AutoScriptMicroscope)
    microscope._microscope = types.SimpleNamespace(
        optics=optics,
        service=types.SimpleNamespace(system=types.SimpleNamespace(name="test")),
        vacuum=types.SimpleNamespace(state="Ready", column_valves=types.SimpleNamespace(state="Opened")),
        detectors=types.SimpleNamespace(get_camera_detector=lambda name: camera),
    )
    microscope._detector_proxies = {}
    return microscope


def optics_for_status(mode):
    return types.SimpleNamespace(
        optical_mode=mode, is_accelerator_on=True, acceleration_voltage=types.SimpleNamespace(value=2e5),
        illumination_mode="Parallel", objective_lens_mode="HM", projector_mode="Imaging", spot_size_index=5,
        is_eftem_on=False, beam_stopper=types.SimpleNamespace(insertion_state="Retracted"),
        blanker=types.SimpleNamespace(is_beam_blanked=False), scan_rotation=0.0, scan_field_of_view=1e-7,
        aperture_mechanisms=types.SimpleNamespace(get_available=lambda: []),
        deflectors=types.SimpleNamespace(get_available_deflectors=lambda: []),
        intensity=1.0, magnification=Steps([8300, 46000, 190000]), beam_diameter=4e-6,
    )


def test_autoscript_setters_and_tem_status_preserve_detector_settings():
    optics = optics_for_status("Tem")
    microscope = driver(optics, camera_sizes=[("Full", 4096), ("Full", 1024), ("Half", 2048)])
    microscope._detector_proxies = {
        "scan": types.SimpleNamespace(imsize=128, dwell_time=2e-6),
        "camera": types.SimpleNamespace(imsize=512, exposure_time=0.2, camera_detector="BM-Ceta"),
    }

    microscope._set_intensity(0.4)
    microscope._set_magnification(50000)
    AutoScriptMicroscope.set_beam_diameter(microscope, 3e-6)
    status = json.loads(ElectronMicroscope.get_parameters(microscope))

    assert optics.intensity == pytest.approx(0.4)
    assert optics.magnification.value is optics.magnification.available_values[1]
    assert status["intensity"] == pytest.approx(0.4)
    assert status["magnification"] == 46000
    assert status["magnification_steps"] == [8300, 46000, 190000]
    assert status["beam_diameter"] == pytest.approx(3e-6)
    assert status["illumination_mode"] == "Parallel"
    assert status["scan"] == {
        "imsize": 128, "dwell_time": 2e-6, "supported_imsizes": [128, 256, 512, 1024, 2048, 4096],
    }
    assert status["camera"] == {
        "imsize": 512, "exposure_time": 0.2, "supported_imsizes": {"Full": [1024, 4096], "Half": [2048]},
    }


def test_autoscript_switches_optical_mode():
    optics = types.SimpleNamespace(optical_mode="Tem")
    AutoScriptMicroscope.set_optical_mode(driver(optics), "stem")
    assert optics.optical_mode == "Stem"
    with pytest.raises(ValueError, match="'TEM' or 'STEM'"):
        AutoScriptMicroscope.set_optical_mode(driver(optics), "diffraction")


def test_autoscript_no_magnification_steps():
    microscope = driver(types.SimpleNamespace(magnification=Steps([])))
    with pytest.raises(ValueError, match="no magnification steps are available"):
        microscope._set_magnification(46000)


def test_autoscript_stem_status_skips_tem_only_values_and_unavailable_illumination():
    class StemOptics:
        optical_mode, is_accelerator_on, acceleration_voltage = "Stem", True, types.SimpleNamespace(value=2e5)
        objective_lens_mode, projector_mode, spot_size_index, is_eftem_on = "HM", "Imaging", 5, False
        beam_stopper = types.SimpleNamespace(insertion_state="Retracted")
        blanker = types.SimpleNamespace(is_beam_blanked=False)
        scan_rotation, scan_field_of_view = 0.0, 1e-7
        aperture_mechanisms = types.SimpleNamespace(get_available=lambda: [])
        deflectors = types.SimpleNamespace(get_available_deflectors=lambda: [])

        @property
        def intensity(self):
            raise AssertionError("intensity must not be read in STEM mode")

        @property
        def magnification(self):
            raise AssertionError("magnification must not be read in STEM mode")

        @property
        def illumination_mode(self):
            raise ApplicationServerException("unavailable")

    status = json.loads(driver(StemOptics())._get_parameters())
    assert status["scan_field_of_view"] == 1e-7
    assert not {"intensity", "magnification", "magnification_steps", "illumination_mode"} & status.keys()


def test_twin_uses_configured_magnification_steps():
    twin = types.SimpleNamespace(magnification_steps=[100.0, 200.0, 500.0])
    DigitalTwin._set_magnification(twin, 250.0)
    assert twin._magnification == 200.0


def test_tango_twin_commands_report_values_and_preserve_settings(twin_proxy, scan_proxy, camera_proxy):
    for name in ("set_intensity", "set_magnification"):
        assert twin_proxy.command_query(name).in_type == tango.CmdArgType.DevDouble
    assert "0 to 1" in twin_proxy.command_query("set_intensity").in_type_desc
    assert "nominal magnification" in twin_proxy.command_query("set_magnification").in_type_desc.lower()

    before = json.loads(twin_proxy.get_parameters())
    try:
        scan_proxy.imsize = 128
        scan_proxy.dwell_time = 2e-6
        camera_proxy.imsize = 512
        camera_proxy.exposure_time = 0.2
        twin_proxy.set_intensity(0.35)
        twin_proxy.set_magnification(44000)
        status = json.loads(twin_proxy.get_parameters())
        assert status["intensity"] == pytest.approx(0.35)
        assert status["magnification"] == 46000
        assert status["scan"] == {"imsize": 128, "dwell_time": pytest.approx(2e-6)}
        assert status["camera"] == {"imsize": 512, "exposure_time": pytest.approx(0.2)}
    finally:
        scan_proxy.imsize = before["scan"]["imsize"]
        scan_proxy.dwell_time = before["scan"]["dwell_time"]
        camera_proxy.imsize = before["camera"]["imsize"]
        camera_proxy.exposure_time = before["camera"]["exposure_time"]
        twin_proxy.set_intensity(before["intensity"])
        twin_proxy.set_magnification(before["magnification"])


def test_tilt_twin_reports_intensity_and_magnification(tilt_twin_proxy):
    before = json.loads(tilt_twin_proxy.get_parameters())
    try:
        tilt_twin_proxy.set_intensity(0.4)
        tilt_twin_proxy.set_magnification(44000)
        parameters = json.loads(tilt_twin_proxy.get_parameters())
        assert parameters["intensity"] == pytest.approx(0.4)
        assert parameters["magnification"] == 46000
    finally:
        tilt_twin_proxy.set_intensity(before["intensity"])
        tilt_twin_proxy.set_magnification(before["magnification"])


@pytest.mark.parametrize(("command", "value", "words"), [
    ("set_intensity", -0.1, "from 0 to 1"),
    ("set_intensity", 1.1, "from 0 to 1"),
    ("set_intensity", float("nan"), "from 0 to 1"),
    ("set_intensity", float("inf"), "from 0 to 1"),
    ("set_magnification", 0.0, "positive number"),
    ("set_magnification", -1.0, "positive number"),
    ("set_magnification", float("nan"), "positive number"),
    ("set_magnification", float("inf"), "positive number"),
])
def test_tango_rejects_invalid_values_without_changing_twin(twin_proxy, command, value, words):
    before = json.loads(twin_proxy.get_parameters())
    with pytest.raises(tango.DevFailed, match=words):
        twin_proxy.command_inout(command, value)
    after = json.loads(twin_proxy.get_parameters())
    assert after["intensity"] == before["intensity"]
    assert after["magnification"] == before["magnification"]


def test_autoscript_commands_are_exposed_through_tango(auto_script_proxy):
    for name in ("set_intensity", "set_magnification"):
        info = auto_script_proxy.command_query(name)
        assert info.in_type == tango.CmdArgType.DevDouble
        assert name.removeprefix("set_") in info.in_type_desc.lower()


def test_autoscript_tango_dispatches_to_backend(auto_script_proxy, monkeypatch):
    calls = []
    monkeypatch.setattr(AutoScriptMicroscope, "_set_intensity", lambda self, value: calls.append(("intensity", value)))
    monkeypatch.setattr(AutoScriptMicroscope, "_set_magnification", lambda self, value: calls.append(("magnification", value)))
    auto_script_proxy.set_intensity(0.0)
    auto_script_proxy.set_intensity(1.0)
    auto_script_proxy.set_magnification(50000.0)
    with pytest.raises(tango.DevFailed, match="from 0 to 1"):
        auto_script_proxy.set_intensity(1.1)
    with pytest.raises(tango.DevFailed, match="positive number"):
        auto_script_proxy.set_magnification(-1.0)
    assert calls == [("intensity", 0.0), ("intensity", 1.0), ("magnification", 50000.0)]


@pytest.mark.parametrize("name", ["_set_intensity", "_set_magnification"])
def test_unsupported_backends_raise(name):
    with pytest.raises(tango.DevFailed, match="does not support setting"):
        getattr(ElectronMicroscope, name)(None, 0.5)
