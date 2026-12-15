import pytest
import yaml

from startup_guis import mcp_gui, server_gui
from startup_guis.qt_compat import QApplication
from startup_guis.shared import CheckBox, write_yaml
from startup_scripts import run_servers


def test_server_gui_builds_server_yaml():
    config = server_gui.server_config_from_values(
        {
            'instrument': {
                'class_name': 'AutoScriptMicroscope',
                'file': 'asyncroscopy/instruments/electron_microscope/auto_script.py',
                'description': 'Real microscope',
            },
            'hardware_host': '10.0.0.1',
            'hardware_port': '9095',
            'hardware_timeout_seconds': '120',
            'devices': {
                'data': {'module_name': 'asyncroscopy.data.data'},
                'scan': {'module_name': 'asyncroscopy.instruments.electron_microscope.hardware.scan'},
            },
            'enabled_devices': {'data': True, 'scan': False},
            'tango_host': 'localhost',
            'tango_port': '9094',
            'reset_database_file': True,
            'tiled_host': 'localhost',
            'tiled_port': '9091',
            'acquisition_dir': 'outputs/tiled_acquisitions',
            'tiled_autostart': True,
            'tiled_register_on_startup': False,
            'device_timeout_seconds': '120',
        }
    )

    assert config['instrument']['file'] == 'asyncroscopy/instruments/electron_microscope/auto_script.py'
    assert config['instrument']['hardware_host'] == '10.0.0.1'
    assert config['instrument']['hardware_port'] == 9095
    assert config['instrument']['timeout_seconds'] == 120
    assert config['devices'] == {'data': {'module_name': 'asyncroscopy.data.data'}}
    assert config['tango'] == {'host': 'localhost', 'port': 9094, 'reset_database_file': True}
    assert config['tiled']['register_on_startup'] is False
    assert config['device_timeout_seconds'] == 120


def test_server_gui_omits_hardware_host_port_for_digital_twin_file():
    config = server_gui.server_config_from_values(
        {
            'instrument': {
                'class_name': 'DigitalTwin',
                'file': 'asyncroscopy/instruments/electron_microscope/digital_twin.py',
                'hardware_host': '10.0.0.1',
                'hardware_port': 9095,
            },
            'hardware_host': '10.0.0.1',
            'hardware_port': '9095',
            'hardware_timeout_seconds': '120',
            'devices': {'data': {'module_name': 'asyncroscopy.data.data'}},
            'enabled_devices': {'data': True},
            'tango_host': 'localhost',
            'tango_port': '9094',
            'reset_database_file': True,
            'tiled_host': 'localhost',
            'tiled_port': '9091',
            'acquisition_dir': 'outputs/tiled_acquisitions',
            'tiled_autostart': True,
            'tiled_register_on_startup': False,
            'device_timeout_seconds': '120',
        }
    )

    assert 'hardware_host' not in config['instrument']
    assert 'hardware_port' not in config['instrument']


def test_server_gui_reads_and_writes_line_and_combo_inputs():
    class FakeLineEdit:
        def __init__(self):
            self.value = ''

        def text(self):
            return self.value

        def setText(self, value):
            self.value = value

    class FakeComboBox:
        def __init__(self):
            self.value = ''

        def currentText(self):
            return self.value

        def setCurrentText(self, value):
            self.value = value

    class FakeGui:
        input_text = server_gui.ServerGui.input_text
        set_input_text = server_gui.ServerGui.set_input_text

    gui = FakeGui()
    gui.inputs = {'line': FakeLineEdit(), 'combo': FakeComboBox()}

    gui.set_input_text('line', 'localhost')
    gui.set_input_text('combo', server_gui.PROJECT_DIR / 'outputs' / 'tiled_acquisitions')

    assert gui.input_text('line') == 'localhost'
    assert gui.input_text('combo') == 'outputs/tiled_acquisitions'


def test_mcp_gui_builds_mcp_yaml():
    config = mcp_gui.mcp_config_from_values(
        {
            'tango_host': '10.0.0.2',
            'tango_port': '9094',
            'name': 'Spectra300_MCP',
            'transport': 'streamable-http',
            'http_host': '0.0.0.0',
            'http_port': '8000',
            'data_device_address': 'asyncroscopy/data/default',
            'quiet': True,
            'blocked_classes': 'DataBase, DServer',
            'blocked_functions': '"*":\n  - Init\n  - Kill\n',
        }
    )

    assert config['tango'] == {'host': '10.0.0.2', 'port': 9094}
    assert config['mcp']['http_host'] == '0.0.0.0'
    assert config['mcp']['blocked_classes'] == ['DataBase', 'DServer']
    assert config['mcp']['blocked_functions'] == {'*': ['Init', 'Kill']}


TWIN = "asyncroscopy/instruments/electron_microscope/digital_twin.py"
SERVERS = "tango: {host: localhost, port: 9094}\ntiled: {host: localhost, port: 9091, acquisition_dir: out}\n"


@pytest.fixture
def window(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    window = server_gui.ServerGui()
    yield window
    window.close()
    app.processEvents()


def test_shipped_configs_round_trip(window, tmp_path):
    paths = server_gui.server_config_paths(server_gui.CONFIG_DIR)
    assert paths
    for path in paths:
        window.load_config_from_path(path)
        saved = write_yaml(tmp_path / path.name, window.current_config())
        original, reloaded = run_servers.load_config(path), run_servers.load_config(saved)
        assert reloaded.support_devices == original.support_devices, path.name
        assert reloaded.instrument.class_name == original.instrument.class_name, path.name
    in_window = window.devices_section.findChildren(CheckBox)
    assert sorted(in_window, key=id) == sorted(window.device_checks.values(), key=id)


def test_devices_come_from_loaded_config(window, tmp_path):
    devices = {"data": {"module_name": "asyncroscopy.data.data"}, "lab_detector": {"module_name": "lab.detector"}}
    path = tmp_path / "lab.yaml"
    path.write_text(f"instrument: {{file: {TWIN}}}\n{SERVERS}" + yaml.safe_dump({"devices": devices}))

    window.load_config_from_path(path)
    assert window.current_config()["devices"] == devices

    window.device_checks["lab_detector"].setChecked(False)
    assert window.current_config()["devices"] == {"data": devices["data"]}


def test_config_list_has_only_accepted_configs(tmp_path):
    (tmp_path / "a.yaml").write_text(f"instrument: {{file: {TWIN}}}\ndevices: {{}}\n{SERVERS}")
    (tmp_path / "b.yml").write_text(f"instrument: {{file: {TWIN}}}\ndevices: {{}}\n{SERVERS}")
    (tmp_path / "mcp.yaml").write_text("mcp: {name: x}\n")
    (tmp_path / "broken.yaml").write_text("devices: [not, a, mapping")
    assert [path.name for path in server_gui.server_config_paths(tmp_path)] == ["a.yaml", "b.yml"]


@pytest.mark.parametrize(
    "text",
    [
        f"instrument: {{file: {TWIN}}}\ndevices: null\n{SERVERS}",
        f"instrument: {{file: BROKEN}}\ndevices: {{}}\n{SERVERS}",
    ],
)
def test_refused_config_changes_nothing(window, tmp_path, text):
    broken = tmp_path / "broken.py"
    broken.write_text("class Broken(:\n")
    path = tmp_path / "bad.yaml"
    path.write_text(text.replace("BROKEN", str(broken)))
    before = window.current_config()

    window.load_config_from_path(path)

    assert window.current_config() == before
    assert f"Not loaded {path}:" in window.output.toPlainText()


def test_dropdown_is_blank_for_a_file_outside_configs(window, tmp_path):
    outside = tmp_path / "DigitalTwin.yaml"
    outside.write_text((server_gui.CONFIG_DIR / "Spectra300.yaml").read_text())

    window.load_config_from_path(outside)
    assert window.config_combo.currentText() == ""

    window.config_combo.textActivated.emit("DigitalTwin.yaml")
    assert window.config_combo.currentText() == "DigitalTwin.yaml"
    assert window.current_config()["instrument"]["file"] == TWIN


def test_refused_pick_keeps_the_loaded_name(window, tmp_path, monkeypatch):
    monkeypatch.setattr(server_gui, "CONFIG_DIR", tmp_path)
    loaded = tmp_path / "DigitalTwin.yaml"
    loaded.write_text((server_gui.DEFAULT_CONFIG_PATH).read_text())
    (tmp_path / "broken.yaml").write_text("devices: null\n")
    window.load_config_from_path(loaded)
    window.config_combo.addItem("broken.yaml")

    window.config_combo.setCurrentText("broken.yaml")
    window.config_combo.textActivated.emit("broken.yaml")

    assert window.config_combo.currentText() == "DigitalTwin.yaml"
