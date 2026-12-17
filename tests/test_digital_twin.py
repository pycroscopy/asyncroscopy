"""
Tests for the DigitalTwin Tango device.
"""

import sys
import os
import json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pathlib import Path

import h5py
import numpy as np
import pytest
import tango

class TestDigitalTwin:

    def test_state_is_on(self, twin_proxy: tango.DeviceProxy):
        assert twin_proxy.state() == tango.DevState.ON

    def test_manufacturer_is_digital_twin(self, twin_proxy: tango.DeviceProxy):
        assert twin_proxy.manufacturer == "UTKTeam"

    @pytest.mark.parametrize("proxy_fixture", ["twin_proxy", "particles_twin_proxy", "tilt_twin_proxy"])
    def test_inherited_instrument_type(self, request, proxy_fixture):
        proxy = request.getfixturevalue(proxy_fixture)
        assert proxy.read_attribute("instrument_type").value == "TEM"

    def test_instrument_type_dispatches_to_override(self, twin_proxy, monkeypatch):
        from asyncroscopy.instruments.electron_microscope.digital_twin import DigitalTwin

        monkeypatch.setattr(DigitalTwin, "read_instrument_type", lambda self: "CUSTOM")
        assert twin_proxy.read_attribute("instrument_type").value == "CUSTOM"

    def test_defocus_commands_round_trip(self, twin_proxy: tango.DeviceProxy):
        twin_proxy.set_defocus(8e-9)

        assert twin_proxy.get_defocus() == pytest.approx(8e-9)

    def test_get_parameters_returns_status_json(self, twin_proxy: tango.DeviceProxy):
        parameters = json.loads(twin_proxy.get_parameters())

        assert parameters["manufacturer"] == "UTKTeam"
        assert parameters["stem_mode"] is True
        assert "defocus_m" in parameters
        assert "stage_position" in parameters
        assert "fov_m" in parameters
        assert parameters["scan_detectors"] == ["haadf"]
        assert parameters["spectrum_detectors"] == ["eds"]
        assert "BM-Ceta" in parameters["camera_detectors"]
        assert "scan" in parameters["device_proxies"]
        assert "detectors" not in parameters, "device roles must not be published as detectors"

    def test_get_parameters_includes_configured_settings(self, twin_proxy, scan_proxy, camera_proxy):
        scan_proxy.set_imsize(64)
        scan_proxy.set_dwell_time(2e-6)
        camera_proxy.set_imsize(256)
        camera_proxy.set_exposure_time(0.2)

        parameters = json.loads(twin_proxy.get_parameters())
        assert parameters["scan"] == {"imsize": 64, "dwell_time": pytest.approx(2e-6)}
        assert parameters["camera"] == {"imsize": 256, "exposure_time": pytest.approx(0.2)}
        assert "scan_imsize" not in parameters
        assert "camera_imsize" not in parameters

    def test_get_parameters_without_camera(self, particles_twin_proxy, scan_proxy):
        parameters = json.loads(particles_twin_proxy.get_parameters())
        assert parameters["scan"]["imsize"] == scan_proxy.imsize
        assert "camera" not in parameters
        assert "camera_detectors" in parameters  # Backend status remains intact.

    def test_get_parameters_preserves_backend_fields(self, twin_proxy, scan_proxy, camera_proxy, monkeypatch):
        from asyncroscopy.instruments.electron_microscope.digital_twin import DigitalTwin

        monkeypatch.setattr(DigitalTwin, "_get_parameters", lambda self: json.dumps({
            "scan": {"imsize": -1, "dwell_time": -1, "other": {"a": 1}},
            "camera": {"imsize": -1, "exposure_time": -1, "other": [1, 2]},
            "scan_imsize": "backend flat field", "other": 42,
        }))
        scan_proxy.set_imsize(128)
        scan_proxy.set_dwell_time(3e-6)
        camera_proxy.set_imsize(512)
        camera_proxy.set_exposure_time(0.3)
        parameters = json.loads(twin_proxy.get_parameters())
        assert parameters["scan"] == {"imsize": 128, "dwell_time": pytest.approx(3e-6), "other": {"a": 1}}
        assert parameters["camera"] == {"imsize": 512, "exposure_time": pytest.approx(0.3), "other": [1, 2]}
        assert parameters["scan_imsize"] == "backend flat field"
        assert parameters["other"] == 42

        scan_proxy.set_imsize(256)
        camera_proxy.set_exposure_time(0.4)
        updated = json.loads(twin_proxy.get_parameters())
        assert updated["scan"]["imsize"] == 256
        assert updated["camera"]["exposure_time"] == pytest.approx(0.4)
        assert updated["scan"]["other"] == {"a": 1}
        assert updated["camera"]["other"] == [1, 2]

    def test_get_parameters_preserves_unconfigured_camera_backend_data(
        self, particles_twin_proxy, monkeypatch
    ):
        from asyncroscopy.instruments.electron_microscope.digital_twin_particles import DigitalTwinParticles

        monkeypatch.setattr(DigitalTwinParticles, "_get_parameters", lambda self: json.dumps({
            "camera": {"backend_setting": 42},
        }))
        parameters = json.loads(particles_twin_proxy.get_parameters())
        assert parameters["camera"] == {"backend_setting": 42}
        assert "scan" in parameters

    def test_get_parameters_without_settings_devices(self):
        from types import SimpleNamespace
        from asyncroscopy.instruments.electron_microscope.electron_microscope import ElectronMicroscope

        device = SimpleNamespace(_detector_proxies={}, _get_parameters=lambda: '{"backend": 1}')
        assert json.loads(ElectronMicroscope.get_parameters(device)) == {"backend": 1}

    @pytest.mark.parametrize(("command", "direction", "unit"), [
        ("set_defocus", "in_type_desc", "meters"),
        ("get_defocus", "out_type_desc", "meters"),
        ("set_fov", "in_type_desc", "meters"),
        ("get_fov", "out_type_desc", "meters"),
        ("set_image_shift", "in_type_desc", "meters"),
        ("get_image_shift", "out_type_desc", "meters"),
        ("set_beam_tilt", "in_type_desc", "radians"),
        ("get_beam_tilt", "out_type_desc", "radians"),
        ("move_stage", "in_type_desc", "degrees"),
        ("get_stage", "out_type_desc", "degrees"),
    ])
    def test_command_unit_metadata(self, twin_proxy, command, direction, unit):
        assert unit in getattr(twin_proxy.command_query(command), direction)

    def test_get_image_returns_saved_hdf5(self, twin_proxy: tango.DeviceProxy, scan_proxy: tango.DeviceProxy):
        scan_proxy.imsize = 32
        scan_proxy.dwell_time = 1e-6

        saved_path = Path(twin_proxy.acquire_scanned_image(["haadf"]))

        assert saved_path.suffix == ".h5"
        assert saved_path.exists()
        with h5py.File(saved_path, "r") as h5:
            image = h5["image/HAADF"][()]
            assert image.shape == (32, 32)
            assert h5["image/HAADF"].attrs["acquisition_type"] == "stem_image"
            assert h5["image/HAADF"].attrs["detector"] == "HAADF"

    def test_stage_navigation_changes_and_restores_view(
        self,
        twin_proxy: tango.DeviceProxy,
        scan_proxy: tango.DeviceProxy,
        monkeypatch: pytest.MonkeyPatch,
    ):
        def fake_stage_render(self, imsize: int, dwell_time: float, detector_list: list):
            self._sync_stage_from_proxy()
            stage_signal = int(round((self._stage_position[0] - self._stage_position[1]) * 1e10))
            return np.full((imsize, imsize), stage_signal, dtype=np.int16)

        from asyncroscopy.instruments.electron_microscope.digital_twin import DigitalTwin

        monkeypatch.setattr(DigitalTwin, "_render_stem_image", fake_stage_render)

        scan_proxy.imsize = 64
        scan_proxy.dwell_time = 1e-6

        twin_proxy.move_stage([0.0, 0.0, 0.0, 0.0, 0.0])
        with h5py.File(twin_proxy.acquire_scanned_image(["haadf"]), "r") as h5:
            image_a = h5["image/HAADF"][()]

        twin_proxy.move_stage([8e-9, -7e-9, 0.0, 0.0, 0.0])
        with h5py.File(twin_proxy.acquire_scanned_image(["haadf"]), "r") as h5:
            image_b = h5["image/HAADF"][()]
        assert not np.array_equal(image_a, image_b)

        twin_proxy.move_stage([0.0, 0.0, 0.0, 0.0, 0.0])
        with h5py.File(twin_proxy.acquire_scanned_image(["haadf"]), "r") as h5:
            image_a_again = h5["image/HAADF"][()]
        assert np.array_equal(image_a, image_a_again)

    def test_spectrum_is_repeatable_at_same_pose_and_beam(
        self,
        twin_proxy: tango.DeviceProxy,
        eds_proxy: tango.DeviceProxy,
    ):
        eds_proxy.exposure_time = 0.05
        twin_proxy.move_stage([0.0, 0.0, 0.0, 0.0, 0.0])
        twin_proxy.place_beam([0.45, 0.55])

        with h5py.File(twin_proxy.acquire_spectrum("eds"), "r") as h5:
            spec_1 = h5["spectrum"][()]
        with h5py.File(twin_proxy.acquire_spectrum("eds"), "r") as h5:
            spec_2 = h5["spectrum"][()]
        assert spec_1.tolist() == spec_2.tolist()
