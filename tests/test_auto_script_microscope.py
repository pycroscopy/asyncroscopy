import asyncio
import json
import types
from pathlib import Path
from unittest.mock import Mock

import h5py
import numpy as np
import pytest
import tango
from autoscript_tem_microscope_client.enumerations import (
    AccuracyLevel,
    CameraType,
    DetectorType,
    EdsDetectorType,
    ExposureTimeType,
    FixedReadoutArea,
    RegionCoordinateSystem,
)
from autoscript_tem_microscope_client.structures import (
    RunObjectiveAutoStigmatorResults,
    RunOptiStemResults,
    RunStemAutoFocusResults,
)

from asyncroscopy.instruments.electron_microscope.auto_script import AutoScriptMicroscope


class FakeDataServer:
    def __init__(self, save_path=None) -> None:
        self.copy_requests = []
        if save_path is not None:
            self.save_path = str(save_path)

    def register_path(self, path: str) -> str:
        return path

    def copy_and_register_remote_file(self, request_json: str) -> str:
        self.copy_requests.append(json.loads(request_json))
        return "registered-stem-data.h5"


class TestAutoScriptMicroscope:
    def test_startup_state_is_on(self, auto_script_proxy: tango.DeviceProxy) -> None:
        assert auto_script_proxy.state() == tango.DevState.ON

    def test_scan_defaults_are_visible_through_proxy(self, scan_proxy: tango.DeviceProxy) -> None:
        scan_proxy.dwell_time = 1e-6
        scan_proxy.imsize = 512
        scan_proxy.scan_region = [0.0, 0.0, 1.0, 1.0]
        assert scan_proxy.state() == tango.DevState.ON
        assert scan_proxy.dwell_time == pytest.approx(1e-6)
        assert scan_proxy.imsize == 512
        assert list(scan_proxy.scan_region) == [0.0, 0.0, 1.0, 1.0]

    def test_acquire_scanned_image_returns_saved_path(
        self,
        auto_script_proxy: tango.DeviceProxy,
        scan_proxy: tango.DeviceProxy,
        patched_path_acquisition: list[dict],
    ) -> None:
        scan_proxy.dwell_time = 1e-6
        scan_proxy.imsize = 512

        saved_path = auto_script_proxy.acquire_scanned_image(["haadf"])

        assert isinstance(saved_path, str)
        assert saved_path.endswith(".h5")
        assert Path(saved_path).read_bytes() == b"fake-h5"
        assert patched_path_acquisition == [
            {
                "imsize": 512,
                "dwell_time": pytest.approx(1e-6),
                "detector_list": ["haadf"],
                "scan_region": [0.0, 0.0, 1.0, 1.0],
            }
        ]

    def test_scan_settings_propagate_into_acquisition(
        self,
        auto_script_proxy: tango.DeviceProxy,
        scan_proxy: tango.DeviceProxy,
        patched_path_acquisition: list[dict],
    ) -> None:
        scan_proxy.dwell_time = 2e-6
        scan_proxy.imsize = 256
        scan_proxy.scan_region = [0.0, 0.0, 1.0, 1.0]

        saved_path = auto_script_proxy.acquire_scanned_image(["haadf"])

        assert Path(saved_path).exists()
        assert patched_path_acquisition[-1] == {
            "imsize": 256,
            "dwell_time": pytest.approx(2e-6),
            "detector_list": ["haadf"],
            "scan_region": [0.0, 0.0, 1.0, 1.0],
        }

    def test_acquire_scanned_image_accepts_detector_list(
        self,
        auto_script_proxy: tango.DeviceProxy,
        scan_proxy: tango.DeviceProxy,
        patched_path_acquisition: list[dict],
    ) -> None:
        scan_proxy.dwell_time = 2e-6
        scan_proxy.imsize = 256
        scan_proxy.scan_region = [0.0, 0.0, 1.0, 1.0]

        saved_path = auto_script_proxy.acquire_scanned_image(["haadf", "bf"])

        assert Path(saved_path).exists()
        assert patched_path_acquisition[-1]["detector_list"] == ["haadf", "bf"]

    def test_scan_region_propagates_into_acquisition(
        self,
        auto_script_proxy: tango.DeviceProxy,
        scan_proxy: tango.DeviceProxy,
        patched_scanned_path_acquisition: list[dict],
    ) -> None:
        scan_proxy.dwell_time = 3e-6
        scan_proxy.imsize = 128
        scan_proxy.scan_region = [0.1, 0.2, 0.3, 0.4]

        saved_path = auto_script_proxy.acquire_scanned_image(["haadf"])

        assert Path(saved_path).read_bytes() == b"fake-stem-h5"
        assert patched_scanned_path_acquisition == [
            {
                "imsize": 128,
                "dwell_time": pytest.approx(3e-6),
                "detector_list": ["haadf"],
                "scan_region": [0.1, 0.2, 0.3, 0.4],
            }
        ]

    def test_scanned_image_helper_uses_relative_region(self, monkeypatch, tmp_path) -> None:
        class FakeImage:
            data = np.array([[1, 2], [3, 4]], dtype=np.uint16)

        class FakeAcquisition:
            def __init__(self) -> None:
                self.settings = None

            def acquire_stem_images_advanced(self, settings):
                self.settings = settings
                return [FakeImage()]

        acquisition = FakeAcquisition()
        microscope = AutoScriptMicroscope.__new__(AutoScriptMicroscope)
        microscope._microscope = types.SimpleNamespace(acquisition=acquisition)
        microscope._detector_proxies = {"data": FakeDataServer()}

        def fake_new_path(device, acquisition_type: str, detector: str, data_server=None, extension="h5"):
            return tmp_path / f"{acquisition_type}_{detector}.h5"

        monkeypatch.setattr("asyncroscopy.data.data_writer.acquisition_filename", fake_new_path)

        saved_path = AutoScriptMicroscope._acquire_scanned_image(
            microscope,
            imsize=128,
            dwell_time=4e-6,
            detector_list=["haadf"],
            scan_region=[0.1, 0.2, 0.3, 0.4],
        )

        settings = acquisition.settings
        assert saved_path.endswith(".h5")
        with h5py.File(saved_path, "r") as h5:
            assert h5["image/HAADF"][()].tolist() == [[1, 2], [3, 4]]
            assert h5["image/HAADF"].attrs["detector"] == "HAADF"
        assert settings.size == 128
        assert settings.dwell_time == pytest.approx(4e-6)
        assert settings.detector_types == ["HAADF"]
        assert settings.region.coordinate_system == RegionCoordinateSystem.RELATIVE
        assert settings.region.rectangle.left == pytest.approx(0.1)
        assert settings.region.rectangle.top == pytest.approx(0.2)
        assert settings.region.rectangle.width == pytest.approx(0.3)
        assert settings.region.rectangle.height == pytest.approx(0.4)

    @pytest.mark.parametrize(
        ("vendor_pixel_size", "expected"),
        [(2e-9, 2e-9), (None, 1e-6 * 0.5 / 128)],
    )
    def test_scanned_image_writes_pixel_size(self, monkeypatch, tmp_path, vendor_pixel_size, expected) -> None:
        monkeypatch.setattr(
            "asyncroscopy.data.data_writer.acquisition_filename",
            lambda device, acquisition_type, detector, data_server=None, extension="h5": tmp_path / "scan.h5",
        )
        pixel_size = types.SimpleNamespace(x=vendor_pixel_size, y=vendor_pixel_size)
        image = types.SimpleNamespace(
            data=np.zeros((2, 2), dtype=np.uint16),
            metadata=types.SimpleNamespace(binary_result=types.SimpleNamespace(pixel_size=pixel_size)),
        )
        microscope = AutoScriptMicroscope.__new__(AutoScriptMicroscope)
        microscope._microscope = types.SimpleNamespace(
            acquisition=types.SimpleNamespace(acquire_stem_images_advanced=lambda settings: [image]),
            optics=types.SimpleNamespace(scan_field_of_view=1e-6),
        )
        microscope._detector_proxies = {"data": FakeDataServer(tmp_path)}

        saved_path = AutoScriptMicroscope._acquire_scanned_image(
            microscope, imsize=128, dwell_time=1e-6, detector_list=["haadf"], scan_region=[0.0, 0.0, 0.5, 0.5],
        )

        with h5py.File(saved_path, "r") as h5:
            assert h5["image/HAADF"].attrs["pixel_size_m"] == pytest.approx(expected)

    def test_scanned_data_advanced_settings_propagate_into_acquisition(
        self,
        auto_script_proxy: tango.DeviceProxy,
        scan_proxy: tango.DeviceProxy,
        patched_scanned_data_acquisition: list[dict],
    ) -> None:
        scan_proxy.dwell_time = 10e-3
        scan_proxy.imsize = 128
        scan_proxy.scan_region = [0.0, 0.0, 0.5, 0.5]

        result = auto_script_proxy.acquire_scanned_data_advanced()

        assert result == "fake-stem-data-key"
        assert patched_scanned_data_acquisition == [
            {
                "imsize": 128,
                "dwell_time": pytest.approx(10e-3),
                "detector": "BM-Ceta",
                "scan_region": [0.0, 0.0, 0.5, 0.5],
            }
        ]

    def test_scanned_data_advanced_places_probe_and_saves_camera_frames(self, tmp_path) -> None:
        class FakeImage:
            def __init__(self, value) -> None:
                self.data = np.full((256, 256), value, dtype=np.int16)

        class FakeAcquisition:
            def __init__(self, optics) -> None:
                self.optics = optics
                self.positions = []
                self.settings = []

            def acquire_camera_image_advanced(self, settings):
                self.positions.append(list(self.optics.paused_scan_beam_position))
                self.settings.append(settings)
                return FakeImage(len(self.positions))

        optics = types.SimpleNamespace(paused_scan_beam_position=[0.1, 0.2])
        acquisition = FakeAcquisition(optics)
        data_server = FakeDataServer(tmp_path)
        microscope = AutoScriptMicroscope.__new__(AutoScriptMicroscope)
        microscope._microscope = types.SimpleNamespace(acquisition=acquisition, optics=optics)
        microscope._detector_proxies = {"data": data_server}

        result = AutoScriptMicroscope._acquire_scanned_data_advanced(microscope, imsize=2, dwell_time=10e-3, detector="bm-ceta", scan_region=[0.25, 0.25, 0.5, 0.5])

        assert acquisition.positions == [
            [0.375, 0.375],
            [0.625, 0.375],
            [0.375, 0.625],
            [0.625, 0.625],
        ]
        assert optics.paused_scan_beam_position == [0.1, 0.2]
        assert all(settings.camera_detector == "BM-Ceta" for settings in acquisition.settings)
        assert all(settings.size == 256 for settings in acquisition.settings)
        assert all(settings.exposure_time == pytest.approx(10e-3) for settings in acquisition.settings)
        assert all(settings.fixed_readout_area == "Half" for settings in acquisition.settings)
        with h5py.File(result, "r") as h5:
            assert h5["stem_data"].shape == (2, 2, 256, 256)
            assert h5["stem_data"][:, :, 0, 0].tolist() == [[1, 2], [3, 4]]
            assert h5["stem_data"].attrs["detector"] == "BM-Ceta"

    def test_camera_settings_propagate_into_acquisition(
        self,
        auto_script_proxy: tango.DeviceProxy,
        camera_proxy: tango.DeviceProxy,
        patched_camera_path_acquisition: list[dict],
    ) -> None:
        camera_proxy.exposure_time = 0.25
        camera_proxy.imsize = 2048
        camera_proxy.readout_area = "Half"
        camera_proxy.camera_detector = "BM-Ceta"
        camera_proxy.frame_combining = 6
        camera_proxy.output_format = ".h5"

        saved_path = auto_script_proxy.acquire_camera_image()

        assert Path(saved_path).read_bytes() == b"fake-camera-h5"
        assert patched_camera_path_acquisition == [
            {
                "imsize": 2048,
                "exposure_time": pytest.approx(0.25),
                "detector": "BM-Ceta",
                "readout_area": "Half",
                "frame_combining": 6,
                "output_format": ".h5",
            }
        ]

    def test_camera_image_helper_builds_advanced_settings_and_saves_hdf5(
        self, monkeypatch, tmp_path
    ) -> None:
        class FakeImage:
            data = np.array([[9, 8], [7, 6]], dtype=np.uint16)

        class FakeAcquisition:
            def __init__(self) -> None:
                self.settings = None

            def acquire_camera_image_advanced(self, settings):
                self.settings = settings
                return FakeImage()

        acquisition = FakeAcquisition()
        microscope = AutoScriptMicroscope.__new__(AutoScriptMicroscope)
        microscope._microscope = types.SimpleNamespace(acquisition=acquisition)
        microscope._detector_proxies = {"data": FakeDataServer()}

        def fake_new_path(
            device, acquisition_type: str, detector: str, data_server=None, extension="h5"
        ):
            return tmp_path / f"{acquisition_type}_{detector}.{extension}"

        monkeypatch.setattr(
            "asyncroscopy.data.data_writer.acquisition_filename", fake_new_path
        )

        result = AutoScriptMicroscope._acquire_camera_image(
            microscope,
            imsize=1024,
            exposure_time=0.5,
            detector="BM-Ceta",
            readout_area="Half",
            frame_combining=6,
        )

        settings = acquisition.settings
        assert settings.camera_detector == CameraType.BM_CETA
        assert settings.size == 1024
        assert settings.exposure_time == pytest.approx(0.5)
        assert settings.fixed_readout_area == FixedReadoutArea.HALF
        assert settings.frame_combining == 6
        with h5py.File(result, "r") as h5:
            assert h5["image"][()].tolist() == [[9, 8], [7, 6]]
            assert h5["image"].attrs["acquisition_type"] == "camera_image"
            assert h5["image"].attrs["detector"] == "BM-Ceta"

    def test_camera_image_helper_honors_tiff_output(self, tmp_path) -> None:
        class FakeImage:
            data = np.array([[1, 2], [3, 4]], dtype=np.uint16)

        class FakeAcquisition:
            def acquire_camera_image_advanced(self, settings):
                return FakeImage()

        microscope = AutoScriptMicroscope.__new__(AutoScriptMicroscope)
        microscope._microscope = types.SimpleNamespace(
            acquisition=FakeAcquisition()
        )
        microscope._detector_proxies = {"data": FakeDataServer(tmp_path)}

        stem = AutoScriptMicroscope._acquire_camera_image(
            microscope,
            imsize=512,
            exposure_time=0.1,
            detector="BM-Ceta",
            readout_area="Full",
            output_format=".tiff",
        )

        assert (tmp_path / f"{stem}_BM-Ceta.tiff").exists()

    def test_camera_device_can_select_flucam(
        self,
        auto_script_proxy: tango.DeviceProxy,
        camera_proxy: tango.DeviceProxy,
        patched_camera_path_acquisition: list[dict],
    ) -> None:
        camera_proxy.camera_detector = "Flucam"
        camera_proxy.exposure_time = 0.5
        camera_proxy.imsize = 1024
        camera_proxy.readout_area = "Full"
        camera_proxy.frame_combining = 1
        camera_proxy.output_format = ".h5"

        saved_path = auto_script_proxy.acquire_camera_image()

        assert Path(saved_path).read_bytes() == b"fake-camera-h5"
        assert patched_camera_path_acquisition == [
            {
                "imsize": 1024,
                "exposure_time": pytest.approx(0.5),
                "detector": "Flucam",
                "readout_area": "Full",
                "frame_combining": 1,
                "output_format": ".h5",
            }
        ]

    def test_spectrum_settings_propagate_into_acquisition(
        self,
        auto_script_proxy: tango.DeviceProxy,
        eds_proxy: tango.DeviceProxy,
        patched_spectrum_path_acquisition: list[dict],
    ) -> None:
        eds_proxy.exposure_time = 0.25

        saved_path = auto_script_proxy.acquire_spectrum("eds")

        assert Path(saved_path).read_bytes() == b"fake-spectrum-h5"
        assert patched_spectrum_path_acquisition == [{"detector_name": "eds", "exposure_time": pytest.approx(0.25)}]

    def test_spectrum_helper_saves_hdf5_and_registers(self, monkeypatch, tmp_path) -> None:
        class FakeSpectrum:
            data = np.array([1, 2, 3], dtype=np.uint32)

        class FakeEds:
            def __init__(self) -> None:
                self.settings = None

            def acquire_spectrum(self, settings):
                self.settings = settings
                return FakeSpectrum()

        eds = FakeEds()
        microscope = AutoScriptMicroscope.__new__(AutoScriptMicroscope)
        microscope._microscope = types.SimpleNamespace(analysis=types.SimpleNamespace(eds=eds))
        microscope._detector_proxies = {"data": FakeDataServer()}

        def fake_new_path(device, acquisition_type: str, detector: str, data_server=None, extension="h5"):
            return tmp_path / f"{acquisition_type}_{detector}.{extension}"

        monkeypatch.setattr("asyncroscopy.data.data_writer.acquisition_filename", fake_new_path)

        result = AutoScriptMicroscope._acquire_spectrum(microscope, "eds", 0.25)

        assert result.endswith(".h5")
        with h5py.File(result, "r") as h5:
            assert h5["spectrum"][()].tolist() == [1, 2, 3]
            assert h5["spectrum"].attrs["acquisition_type"] == "spectrum"
            assert "offset" not in h5["spectrum"].attrs
            assert "dispersion" not in h5["spectrum"].attrs
        assert eds.settings.eds_detector == EdsDetectorType.SUPER_X
        assert eds.settings.dispersion == 5
        assert eds.settings.exposure_time == pytest.approx(0.25)
        assert eds.settings.exposure_time_type == ExposureTimeType.LIVE_TIME

    def test_defocus_helpers_read_and_write_autoscript_optics(self) -> None:
        optics = types.SimpleNamespace(defocus=0.0)
        microscope = AutoScriptMicroscope.__new__(AutoScriptMicroscope)
        microscope._microscope = types.SimpleNamespace(optics=optics)

        AutoScriptMicroscope._set_defocus(microscope, 8e-9)

        assert optics.defocus == pytest.approx(8e-9)
        assert AutoScriptMicroscope._get_defocus(microscope) == pytest.approx(8e-9)

    def test_disconnect_sets_state_off(self, auto_script_proxy: tango.DeviceProxy) -> None:
        auto_script_proxy.Disconnect()
        assert auto_script_proxy.state() == tango.DevState.OFF

    def test_connect_restores_state_on(self, auto_script_proxy: tango.DeviceProxy) -> None:
        auto_script_proxy.Disconnect()
        assert auto_script_proxy.state() == tango.DevState.OFF

        auto_script_proxy.Connect()
        assert auto_script_proxy.state() == tango.DevState.ON


@pytest.mark.parametrize(("offset", "dispersion"), [(-12.5, 2.5), (125.0, 7.25)])
def test_eds_spectrum_saves_vendor_calibration(tmp_path, offset, dispersion):
    from autoscript_tem_microscope_client.structures import (
        AdornedSpectrum, AdornedImageMetadata, AdornedImageMetadataBinaryResult,
        AdornedImageMetadataAnalyticalDetector,
    )
    from autoscript_tem_toolkit._plot_utilities import get_spectrum_values

    spectrum = AdornedSpectrum(
        np.array([11, 22, 33], dtype=np.uint16),
        AdornedImageMetadata(
            binary_result=AdornedImageMetadataBinaryResult(detector="EDS2"),
            analytical_detectors=[AdornedImageMetadataAnalyticalDetector(
                detector_name="EDS2", offset_energy=offset, dispersion=dispersion,
            )],
        ),
    )
    energies, _ = get_spectrum_values(spectrum)
    eds = Mock()
    eds.acquire_spectrum.return_value = spectrum
    device = types.SimpleNamespace(
        _microscope=types.SimpleNamespace(analysis=types.SimpleNamespace(eds=eds)),
        _detector_proxies={"data": FakeDataServer(tmp_path)},
    )
    result = AutoScriptMicroscope._acquire_spectrum(device, "eds", 0.25)

    with h5py.File(result, "r") as h5:
        dataset = h5["spectrum"]
        np.testing.assert_array_equal(dataset[()], spectrum.data)
        assert dataset.attrs["offset"] == pytest.approx(energies[0])
        assert dataset.attrs["start_energy"] == pytest.approx(energies[0])
        assert dataset.attrs["dispersion"] == pytest.approx(energies[1] - energies[0])
        assert dataset.attrs["energy_units"] == "eV"
        assert dataset.attrs["dispersion_units"] == "eV/channel"


def test_eds_spectrum_uses_toolkit_axis_without_changing_counts(monkeypatch):
    import autoscript_tem_toolkit._plot_utilities as toolkit

    spectrum = types.SimpleNamespace(data=np.array([1, 2, 3]))
    eds = Mock()
    eds.acquire_spectrum.return_value = spectrum
    device = types.SimpleNamespace(
        _microscope=types.SimpleNamespace(analysis=types.SimpleNamespace(eds=eds)),
        _detector_proxies={},
    )
    toolkit_call = Mock(return_value=(np.array([-3.0, -1.5, 0.0]), np.array([10, 20, 30])))
    monkeypatch.setattr(toolkit, "get_spectrum_values", toolkit_call)
    save = Mock(return_value="saved")
    monkeypatch.setattr("asyncroscopy.instruments.electron_microscope.auto_script.save_acquisition", save)

    assert AutoScriptMicroscope._acquire_spectrum(device, "eds", 0.25) == "saved"
    toolkit_call.assert_called_once_with(spectrum)
    assert save.call_args.args[4] is spectrum
    assert save.call_args.kwargs["dataset_attrs"] == {
        "offset": -3.0, "start_energy": -3.0, "dispersion": 1.5,
        "energy_units": "eV", "dispersion_units": "eV/channel",
    }


@pytest.mark.parametrize("energies", [None, [], [3], [0, float("nan"), 2],
                                       [0, float("inf"), 2], [1, 1, 1],
                                       [3, 2, 1], [0, 1, 3], [0, 1]])
def test_eds_spectrum_missing_or_invalid_calibration_does_not_prevent_save(monkeypatch, energies):
    import autoscript_tem_toolkit._plot_utilities as toolkit

    spectrum = types.SimpleNamespace(data=np.array([1, 2, 3]))
    eds = Mock()
    eds.acquire_spectrum.return_value = spectrum
    device = types.SimpleNamespace(
        _microscope=types.SimpleNamespace(analysis=types.SimpleNamespace(eds=eds)),
        _detector_proxies={},
    )
    toolkit_call = (Mock(side_effect=ValueError("missing metadata")) if energies is None
                    else Mock(return_value=(energies, spectrum.data)))
    monkeypatch.setattr(toolkit, "get_spectrum_values", toolkit_call)
    save = Mock(return_value="saved")
    monkeypatch.setattr("asyncroscopy.instruments.electron_microscope.auto_script.save_acquisition", save)

    assert AutoScriptMicroscope._acquire_spectrum(device, "eds", 0.25) == "saved"
    toolkit_call.assert_called_once_with(spectrum)
    assert save.call_args.args[4] is spectrum
    assert save.call_args.kwargs["dataset_attrs"] is None


@pytest.mark.parametrize("counts", [[], [17]])
def test_eds_spectrum_with_fewer_than_two_channels_has_no_calibration(monkeypatch, counts):
    import autoscript_tem_toolkit._plot_utilities as toolkit

    spectrum = types.SimpleNamespace(data=np.array(counts))
    eds = Mock()
    eds.acquire_spectrum.return_value = spectrum
    device = types.SimpleNamespace(
        _microscope=types.SimpleNamespace(analysis=types.SimpleNamespace(eds=eds)),
        _detector_proxies={},
    )
    monkeypatch.setattr(toolkit, "get_spectrum_values", lambda source: (np.arange(len(source.data)), source.data))
    save = Mock(return_value="saved")
    monkeypatch.setattr("asyncroscopy.instruments.electron_microscope.auto_script.save_acquisition", save)

    assert AutoScriptMicroscope._acquire_spectrum(device, "eds", 0.25) == "saved"
    assert save.call_args.args[4] is spectrum
    assert save.call_args.kwargs["dataset_attrs"] is None


def autofocus_device(mode):
    auto = Mock()
    auto.run_stem_auto_focus.return_value = RunStemAutoFocusResults(astigmatism=2e-9, defocus=-3e-9)
    auto.run_opti_stem.return_value = RunOptiStemResults(quality="Poor")
    auto.run_objective_auto_stigmator.return_value = RunObjectiveAutoStigmatorResults(
        astigmatism=4e-9, astigmatism_orientation=0.2, astigmatism_fit_error=0.8, is_reliable=False
    )
    device = types.SimpleNamespace(_microscope=types.SimpleNamespace(
        optics=types.SimpleNamespace(optical_mode=mode), auto_functions=auto
    ))
    return device, auto


def test_stem_autofocus_orders_vendor_calls_and_returns_quality():
    device, auto = autofocus_device("Stem")

    result = AutoScriptMicroscope._auto_focus(device)

    assert [call[0] for call in auto.method_calls] == ["run_stem_auto_focus", "run_opti_stem"]
    coarse = auto.run_stem_auto_focus.call_args.args[0]
    assert coarse.scanning_detector == DetectorType.HAADF
    assert coarse.accuracy_level == AccuracyLevel.COARSE
    assert coarse.reset_beam_blanker_afterwards is True
    assert auto.run_opti_stem.call_args.args[0].method == "C1A1"
    assert result == {
        "mode": "Stem", "coarse": {"defocus": -3e-9, "astigmatism": 2e-9},
        "opti_stem": {"quality": "Poor"},
    }


def test_tem_autofocus_returns_vendor_reliability():
    device, auto = autofocus_device("Tem")

    result = AutoScriptMicroscope._auto_focus(device)

    assert [call[0] for call in auto.method_calls] == ["run_objective_auto_stigmator"]
    assert auto.run_objective_auto_stigmator.call_args.args[0].camera_detector == CameraType.FLUCAM
    assert result == {"mode": "Tem", "objective_auto_stigmator": {
        "astigmatism": 4e-9, "astigmatism_orientation": 0.2,
        "astigmatism_fit_error": 0.8, "is_reliable": False,
    }}


@pytest.mark.parametrize(("mode", "method"), [
    ("Stem", "run_stem_auto_focus"),
    ("Stem", "run_opti_stem"),
    ("Tem", "run_objective_auto_stigmator"),
])
def test_autofocus_propagates_vendor_failure(mode, method):
    device, auto = autofocus_device(mode)
    error = RuntimeError("vendor autofocus failure")
    getattr(auto, method).side_effect = error

    with pytest.raises(RuntimeError) as exc:
        AutoScriptMicroscope._auto_focus(device)
    assert exc.value is error
    if method == "run_stem_auto_focus":
        auto.run_opti_stem.assert_not_called()


def test_autofocus_rejects_invalid_mode_and_disconnection():
    device, auto = autofocus_device("Diffraction")
    with pytest.raises(ValueError, match="Unsupported.*Diffraction"):
        AutoScriptMicroscope._auto_focus(device)
    assert not auto.method_calls
    device._microscope = None
    with pytest.raises(ConnectionError, match="not connected"):
        AutoScriptMicroscope._auto_focus(device)


@pytest.mark.parametrize(("method", "mode", "field"), [
    ("_set_image_shift", "Stem", "beam_shift"),
    ("_set_image_shift", "Tem", "image_shift"),
    ("_set_beam_tilt", "Stem", "beam_tilt"),
])
def test_deflector_failure_is_logged_and_raised(method, mode, field):
    error = RuntimeError(f"failed {field}")

    class Deflectors:
        def __setattr__(self, name, value):
            assert name == field
            raise error

    log = Mock()
    device = types.SimpleNamespace(
        _microscope=types.SimpleNamespace(optics=types.SimpleNamespace(
            optical_mode=mode, deflectors=Deflectors())), error_stream=log
    )
    with pytest.raises(RuntimeError) as exc:
        getattr(AutoScriptMicroscope, method)(device, [1, 2])
    assert exc.value is error
    assert str(error) in log.call_args.args[0]


def test_scanned_image_refuses_non_preset_size_before_scanning():
    acquisition = Mock()
    device = types.SimpleNamespace(_microscope=types.SimpleNamespace(acquisition=acquisition))
    with pytest.raises(ValueError, match="not an AutoScript preset"):
        AutoScriptMicroscope._acquire_scanned_image(device, 500, 1e-6)
    acquisition.acquire_stem_images_advanced.assert_not_called()


def test_scanned_image_does_not_retry_vendor_task_error():
    error = RuntimeError("another scan task is active")
    acquisition = Mock()
    acquisition.acquire_stem_images_advanced.side_effect = error
    device = types.SimpleNamespace(_microscope=types.SimpleNamespace(acquisition=acquisition))
    with pytest.raises(RuntimeError) as exc:
        AutoScriptMicroscope._acquire_scanned_image(device, 128, 1e-6)
    assert exc.value is error
    acquisition.acquire_stem_images_advanced.assert_called_once()


def test_autofocus_json_and_failures_over_tango_and_mcp(auto_script_proxy, monkeypatch):
    from fastmcp import Client
    from fastmcp.exceptions import ToolError
    from asyncroscopy.mcp.mcp_server import MCPServer

    fake, auto = autofocus_device("Stem")
    original = AutoScriptMicroscope._auto_focus
    monkeypatch.setattr(AutoScriptMicroscope, "_auto_focus", lambda self: original(fake))
    assert json.loads(auto_script_proxy.auto_focus())["opti_stem"]["quality"] == "Poor"
    acquisition = Mock()
    acquisition.acquire_stem_images_advanced.side_effect = RuntimeError("another scan task is active")
    scan_device = types.SimpleNamespace(_microscope=types.SimpleNamespace(acquisition=acquisition))
    scan_original = AutoScriptMicroscope._acquire_scanned_image
    monkeypatch.setattr(AutoScriptMicroscope, "_acquire_scanned_image",
                        lambda self, *args: scan_original(scan_device, *args))
    with pytest.raises(tango.DevFailed, match="another scan task is active"):
        auto_script_proxy.acquire_scanned_image(["haadf"])
    acquisition.acquire_stem_images_advanced.assert_called_once()

    device_name = "asyncroscopy/autoscriptmicroscope/default"

    class FakeDatabase:
        def get_device_exported(self, pattern):
            return types.SimpleNamespace(value_string=[device_name])

        def get_device_name(self, server, device_class):
            return [device_name]

        def get_device_property_list(self, name, pattern):
            return []

    monkeypatch.setattr("asyncroscopy.mcp.mcp_server.Database", lambda host, port: FakeDatabase())
    monkeypatch.setattr("asyncroscopy.mcp.mcp_server.DeviceProxy", lambda name: auto_script_proxy)
    server = MCPServer("test", "localhost", 1234, blocked_functions={}, blocked_classes=[],
                       data_device_address="", include_only_functions=["auto_focus", "acquire_scanned_image"], verbose=False)
    server.setup(print_summary=False)

    async def check():
        async with Client(server.mcp) as client:
            tools = {t.meta["asyncroscopy"]["command"]: t for t in await client.list_tools()
                     if (t.meta or {}).get("asyncroscopy")}
            tool = tools["auto_focus"]
            result = await client.call_tool(tool.name, {})
            assert json.loads(result.structured_content["result"])["opti_stem"]["quality"] == "Poor"
            auto.run_stem_auto_focus.side_effect = RuntimeError("vendor autofocus failure")
            with pytest.raises(ToolError, match="vendor autofocus failure"):
                await client.call_tool(tool.name, {})
            with pytest.raises(ToolError, match="another scan task is active"):
                await client.call_tool(tools["acquire_scanned_image"].name, {"detector_list": ["haadf"]})

    asyncio.run(check())
    assert acquisition.acquire_stem_images_advanced.call_count == 2
    with pytest.raises(tango.DevFailed, match="vendor autofocus failure"):
        auto_script_proxy.auto_focus()


def test_tilt_twin_autofocus_returns_json_null(tilt_twin_proxy):
    assert json.loads(tilt_twin_proxy.auto_focus()) is None
