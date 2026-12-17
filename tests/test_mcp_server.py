"""End-to-end DB-mode tests for MCP + DigitalTwin integration."""

from __future__ import annotations

import os
import json
import socket
import subprocess
import sys
import tempfile
import time
import base64
from dataclasses import dataclass
from pathlib import Path
from typing import Generator
from types import SimpleNamespace

import pytest
import tango

import asyncio

import numpy as np
from fastmcp import Client

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastmcp.tools import ToolResult

from asyncroscopy.data.data_writer import IMAGE_KEY, SPECTRUM_KEY
from asyncroscopy.mcp.mcp_server import COMMAND_TIMEOUT_MILLIS, MCPServer


def mcp_kwargs(**overrides):
    config = {
        "blocked_classes": ["DataBase", "DServer"],
        "blocked_functions": {"*": ["Init"]},
        "data_device_address": "asyncroscopy/data/default",
    }
    config.update(overrides)
    return config


@dataclass
class ManagedProcess:
    """A subprocess wrapper with a name for logging."""

    name: str
    process: subprocess.Popen[str]


@pytest.mark.skip(
    reason=(
        "DB-mode Tango discovery cannot safely run in the same interpreter as "
        "the in-process MultiDeviceTestContext. Server startup is covered by "
        "tests/test_server_startup.py."
    )
)
class TestMCPServerDBMode:
    """Test suite for MCP server in DB mode with DigitalTwin."""

    @staticmethod
    def wait_for_device_ready(device_name: str, timeout: float = 10.0) -> None:
        """Wait until a Tango device can be opened and pinged successfully."""
        start = time.monotonic()
        last_error: Exception | None = None

        while time.monotonic() - start < timeout:
            try:
                dev = tango.DeviceProxy(device_name)
                dev.ping()
                return
            except Exception as exc:
                last_error = exc
                time.sleep(0.1)

        raise TimeoutError(f"Timed out waiting for device '{device_name}' readiness. Last error: {last_error}")

    @staticmethod
    def find_free_port(host: str = "127.0.0.1") -> int:
        """Find an available port."""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((host, 0))
            return int(sock.getsockname()[1])

    @staticmethod
    def make_env(tango_host: str) -> dict[str, str]:
        """Create environment with TANGO_HOST and unbuffered output."""
        env = os.environ.copy()
        env["TANGO_HOST"] = tango_host
        env["PYTHONUNBUFFERED"] = "1"
        return env

    @staticmethod
    def wait_for_process_output(
        proc: subprocess.Popen[str],
        expected_text: str,
        timeout: float,
        process_name: str,
    ) -> None:
        """Wait for a process to output a specific string."""
        start = time.monotonic()
        seen_lines: list[str] = []

        while time.monotonic() - start < timeout:
            if proc.poll() is not None:
                output = "\n".join(seen_lines)
                raise RuntimeError(
                    f"{process_name} exited early with code {proc.returncode}.\n"
                    f"Observed output:\n{output}"
                )

            line = proc.stdout.readline() if proc.stdout else ""
            if line:
                line = line.rstrip("\n")
                seen_lines.append(line)
                print(f"[{process_name}] {line}")
                if expected_text in line:
                    return
            else:
                time.sleep(0.05)

        output = "\n".join(seen_lines)
        raise TimeoutError(
            f"Timed out waiting for '{expected_text}' from {process_name}.\n"
            f"Observed output:\n{output}"
        )

    @staticmethod
    def stop_process(managed: ManagedProcess, timeout: float = 5.0) -> None:
        """Terminate a managed process."""
        proc = managed.process
        if proc.poll() is not None:
            return

        print(f"[shutdown] terminating {managed.name} (pid={proc.pid})")
        proc.terminate()
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            print(f"[shutdown] killing {managed.name} (pid={proc.pid})")
            proc.kill()
            proc.wait(timeout=timeout)

    def start_tango_db(
        self,
        python_bin: str,
        tango_host: str,
        work_dir: Path,
        timeout: float,
    ) -> ManagedProcess:
        """Start the Tango database server."""
        env = self.make_env(tango_host)
        proc = subprocess.Popen(
            [python_bin, "-m", "tango.databaseds.database", "2"],
            cwd=work_dir,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        managed = ManagedProcess(name="tango-db", process=proc)
        self.wait_for_process_output(proc, "Ready to accept request", timeout, managed.name)
        return managed

    @staticmethod
    def register_digital_twin(
        db_host: str, db_port: int, instance: str, device_name: str
    ) -> None:
        """Register DigitalTwin device in Tango DB."""
        db = tango.Database(db_host, db_port)
        info = tango.DbDevInfo()
        info.server = f"DigitalTwin/{instance}"
        info._class = "DigitalTwin"
        info.name = device_name

        try:
            db.add_device(info)
            print(f"[register] registered: {device_name}")
        except tango.DevFailed:
            print(f"[register] device already present: {device_name}")

    def start_digital_twin(
        self,
        python_bin: str,
        tango_host: str,
        instance: str,
        timeout: float,
    ) -> ManagedProcess:
        """Start the DigitalTwin device server."""
        env = self.make_env(tango_host)
        proc = subprocess.Popen(
            [python_bin, "-m", "asyncroscopy.instruments.electron_microscope.digital_twin", instance],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        managed = ManagedProcess(name="digital-twin", process=proc)
        self.wait_for_process_output(
            proc, "Ready to accept request", timeout, managed.name
        )
        return managed

    @pytest.fixture(scope="class")
    def test_infrastructure(self) -> Generator[tuple[str, int], None, None]:
        """Pytest fixture that sets up the complete test infrastructure (DB + Digital Twin)."""
        host = "127.0.0.1"
        port = self.find_free_port(host)
        tango_host = f"{host}:{port}"
        python_bin = __import__("sys").executable

        print(f"\n[config] TANGO_HOST={tango_host}")
        os.environ["TANGO_HOST"] = tango_host

        managed_procs: list[ManagedProcess] = []

        try:
            # Start Tango DB
            with tempfile.TemporaryDirectory(prefix="tango-db-") as db_dir:
                db_path = Path(db_dir)
                print(f"[config] tango-db working dir={db_path}")

                try:
                    db_proc = self.start_tango_db(
                        python_bin=python_bin,
                        tango_host=tango_host,
                        work_dir=db_path,
                        timeout=30.0,
                    )
                except Exception as exc:
                    pytest.skip(f"Tango DB could not be started in this environment: {exc}")
                managed_procs.append(db_proc)

                # Register and start Digital Twin
                instance = "test_instance"
                device_name = "asyncroscopy/digitaltwin/default"
                self.register_digital_twin(host, port, instance, device_name)

                try:
                    twin_proc = self.start_digital_twin(
                        python_bin=python_bin,
                        tango_host=tango_host,
                        instance=instance,
                        timeout=30.0,
                    )
                except Exception as exc:
                    pytest.skip(f"DigitalTwin server could not be started in this environment: {exc}")
                managed_procs.append(twin_proc)

                try:
                    self.wait_for_device_ready(device_name, timeout=10.0)
                except Exception as exc:
                    pytest.skip(f"DigitalTwin not ready for queries: {exc}")

                yield host, port

        finally:
            # Cleanup in reverse order
            for proc in reversed(managed_procs):
                self.stop_process(proc)

    def test_mcp_tool_discovery(
        self,
        test_infrastructure: tuple[str, int],
    ) -> None:
        """Test that MCP discovers all Tango device tools."""
        host, port = test_infrastructure

        # Create MCPServer and discover tools
        server = MCPServer(name="MCPServerTest", tango_host=host, tango_port=port, **mcp_kwargs())

        server.setup(print_summary=True)
        tools = server.tools

        mcp_tools = asyncio.run(server.mcp.list_tools())
        mcp_tool_names = {tool.name for tool in mcp_tools}
        assert "list_devices" in mcp_tool_names, (
            "list_devices should be auto-registered as an MCP tool"
        )

        # Verify DigitalTwin was discovered
        assert "DigitalTwin" in tools, "DigitalTwin class not found in MCP tool discovery"

        # Verify expected tools exist
        digital_twin_tools = tools["DigitalTwin"]
        expected_tools = {
            "Connect",
            "Disconnect",
            "acquire_scanned_image",
        }

        for expected_tool in expected_tools:
            assert expected_tool in digital_twin_tools, (
                f"Expected tool {expected_tool} not found"
            )

        # Verify blocked classes are not exposed
        assert "DataBase" not in tools, "DataBase should be blocked"
        assert "DServer" not in tools, "DServer should be blocked"

    def test_list_devices_is_available(
        self,
        test_infrastructure: tuple[str, int],
    ) -> None:
        """Test that list_devices MCPServer method is available."""
        host, port = test_infrastructure

        server = MCPServer(
            name="MCPServerTest",
            tango_host=host,
            tango_port=port,
            **mcp_kwargs(),
        )

        server.setup(print_summary=False)

        # Verify list_devices method exists
        assert hasattr(server, "list_devices"), "list_devices method not found on MCPServer"

        # Call it to verify it works
        deadline = time.monotonic() + 3.0
        has_digital_twin = False
        devices: list[str] = []

        # Tango DB can transiently reject very early connection attempts.
        while time.monotonic() < deadline and not has_digital_twin:
            devices = server.list_devices()
            assert isinstance(devices, list), "list_devices should return a list"

            for device_name in devices:
                try:
                    dev = tango.DeviceProxy(device_name)
                    if dev.info().dev_class == "DigitalTwin":
                        has_digital_twin = True
                        break
                except Exception:
                    continue

            if not has_digital_twin:
                time.sleep(0.1)

        assert has_digital_twin, f"No DigitalTwin-class device found in list_devices output: {devices}"

    def test_blocked_classes_respected(
        self,
        test_infrastructure: tuple[str, int],
    ) -> None:
        """Test that blocked_classes parameter is respected."""
        host, port = test_infrastructure

        server = MCPServer(
            name="MCPServerTest",
            tango_host=host,
            tango_port=port,
            **mcp_kwargs(blocked_classes=["DataBase", "DServer", "DigitalTwin"]),
        )

        server.setup(print_summary=False)
        tools = server.tools

        # Verify blocked classes are not in tools
        for blocked_class in ["DataBase", "DServer", "DigitalTwin"]:
            assert blocked_class not in tools, f"Blocked class {blocked_class} was exposed"


class TestMCPSerialization:
    def test_devencoded_type_maps_to_object_schema(self) -> None:
        mapped = MCPServer._tango_type_to_python(tango.CmdArgType.DevEncoded)
        assert mapped is dict

    def test_devencoded_payload_is_json_safe(self) -> None:
        normalized = MCPServer._normalize_command_result(
            tango.CmdArgType.DevEncoded,
            ('{"shape":[2,2],"dtype":"uint8"}', b"\x00\x01\xff\x10"),
        )

        assert isinstance(normalized, dict)
        assert normalized["encoding"] == "base64"
        assert normalized["metadata"] == {"shape": [2, 2], "dtype": "uint8"}
        assert isinstance(normalized["payload"], str)
        assert base64.b64decode(normalized["payload"]) == b"\x00\x01\xff\x10"

    def test_numpy_to_python_converts_nested_structures(self) -> None:
        payload = {
            "array": np.array([1, 2], dtype=np.int64),
            "scalar": np.float32(1.5),
            "tuple": (np.int32(3), np.array([[4, 5]], dtype=np.int64)),
            "list": [np.uint8(6)],
        }

        converted = MCPServer._numpy_to_python(payload)

        assert converted == {
            "array": [1, 2],
            "scalar": 1.5,
            "tuple": (3, [[4, 5]]),
            "list": [6],
        }
        assert isinstance(converted["tuple"], tuple)

    def test_normalize_command_result_converts_numpy_non_encoded(self) -> None:
        result = np.array([1, 2, 3], dtype=np.uint16)
        normalized = MCPServer._normalize_command_result(tango.CmdArgType.DevString, result)
        assert normalized == [1, 2, 3]

    def test_normalize_command_result_converts_numpy_nested(self) -> None:
        result = {
            "array": np.array([1, 2], dtype=np.int64),
            "scalar": np.float32(1.25),
            "nested": {"values": [np.uint8(3), np.array([[4, 5]])]},
        }

        normalized = MCPServer._normalize_command_result(tango.CmdArgType.DevString, result)

        assert normalized == {
            "array": [1, 2],
            "scalar": 1.25,
            "nested": {"values": [3, [[4, 5]]]},
        }

    def test_get_data_from_key_reads_remote_tiled_preview(self, monkeypatch) -> None:
        monkeypatch.setattr("asyncroscopy.mcp.mcp_server.Database", lambda host, port: None)

        class FakeArray:
            metadata = {"detector": "HAADF"}
            shape = (3, 3)
            dtype = np.dtype("int64")

            def read(self, slices=None):
                array = np.arange(9).reshape(3, 3)
                return array[slices] if slices else array

        class FakeContainer(dict):
            metadata = {"source": "microscope"}

        tiled_node = FakeContainer(image=FakeContainer(HAADF=FakeArray()))

        class FakeDataProxy:
            def get_config(self):
                return json.dumps({"uri": "http://microscope:9091"})

        monkeypatch.setattr("asyncroscopy.mcp.mcp_server.DeviceProxy", lambda address: FakeDataProxy())
        monkeypatch.setattr(
            "asyncroscopy.mcp.mcp_server.from_uri",
            lambda uri: {"frame.h5": tiled_node},
        )

        server = MCPServer("test", "localhost", 1234, **mcp_kwargs(), verbose=False)
        result = server.get_data_from_key("frame.h5", max_values=4)

        assert result["key"] == "frame.h5"
        assert result["uri"] == "http://microscope:9091"
        assert result["format"] == "hdf5"
        assert result["attrs"] == {"source": "microscope"}
        assert result["datasets"] == [
            {
                "name": "image/HAADF",
                "shape": [3, 3],
                "dtype": "int64",
                "attrs": {"detector": "HAADF"},
                "preview": [0, 1, 2, 3],
            }
        ]


class TestMCPServerTypeMapping:
    def test_tango_types_map_to_python(self) -> None:
        assert MCPServer._tango_type_to_python(tango.CmdArgType.DevString) is str
        assert MCPServer._tango_type_to_python(tango.CmdArgType.DevVarDoubleArray) == list[float]
        assert MCPServer._tango_type_to_python(tango.CmdArgType.DevUChar) == np.uint8
        assert MCPServer._tango_type_to_python(tango.CmdArgType.DevEncoded) is dict


class TestMCPToolInvocation:
    def test_wrapper_supports_positional_and_keyword(self, monkeypatch) -> None:
        # Mock Database and DeviceProxy to avoid connection errors
        monkeypatch.setattr("asyncroscopy.mcp.mcp_server.Database", lambda host, port: None)

        # Mock objects for wrapping
        def mock_func(val):
            return val

        cmd_info = type(
            "CommandInfo",
            (),
            {
                "in_type": tango.CmdArgType.DevString,
                "out_type": tango.CmdArgType.DevString,
                "in_type_desc": ":param config_json: (not documented)\n:type config_json: DevString",
                "out_type_desc": "result",
            },
        )

        server = MCPServer("test", "localhost", 1234, **mcp_kwargs())
        wrapper = server._create_wrapper(mock_func, cmd_info, "MyCmd", "MyClass")

        # 1. Positional call
        assert wrapper("hello") == "hello"

        # 2. Keyword call with the generic Tango argument name
        import inspect

        sig = inspect.signature(wrapper)
        param_name = list(sig.parameters.keys())[0]        
        assert param_name == "config_json" 
        assert wrapper(**{param_name: "world"}) == "world"

    def test_void_wrapper_supports_no_args(self, monkeypatch) -> None:
        monkeypatch.setattr("asyncroscopy.mcp.mcp_server.Database", lambda host, port: None)

        def mock_func():
            return "done"

        cmd_info = type(
            "CommandInfo",
            (),
            {
                "in_type": tango.CmdArgType.DevVoid,
                "out_type": tango.CmdArgType.DevString,
                "in_type_desc": "",
                "out_type_desc": "",
            },
        )

        server = MCPServer("test", "localhost", 1234, **mcp_kwargs())
        wrapper = server._create_wrapper(mock_func, cmd_info, "VoidCmd", "MyClass")

        assert wrapper() == "done"

    def test_wrapper_previews__commands_out_desc(self, monkeypatch) -> None:
        monkeypatch.setattr("asyncroscopy.mcp.mcp_server.Database", lambda host, port: None)
        cmd_info = type(
            "CommandInfo",
            (),
            {
                "in_type": tango.CmdArgType.DevVoid,
                "out_type": tango.CmdArgType.DevString,
                "in_type_desc": "",
                "out_type_desc": SPECTRUM_KEY,
            },
        )
        server = MCPServer("test", "localhost", 1234, **mcp_kwargs())
        monkeypatch.setattr(server, "_fetch_preview", lambda key, kinds=(): (None, "Tiled is down"))

        result = server._create_wrapper(lambda: "spectrum_eds.h5", cmd_info, "Acquire", "MyClass")()

        assert isinstance(result, ToolResult)
        assert result.structured_content == {"result": "spectrum_eds.h5"}


class TestMCPRegistration:
    def test_setup_registers_native_tools(self, monkeypatch) -> None:
        monkeypatch.setattr("asyncroscopy.mcp.mcp_server.Database", lambda host, port: None)

        server = MCPServer("test", "localhost", 1234, **mcp_kwargs(), verbose=False)
        calls = []

        def record_tool(method):
            calls.append(method.__name__)

        monkeypatch.setattr(server.mcp, "add_tool", record_tool)
        monkeypatch.setattr(server, "_find_tools", lambda: {})

        server.setup(print_summary=False)

        assert set(calls) == {"get_data_from_key", "list_devices"}


@pytest.fixture
def discovery_server(monkeypatch):
    names = [
        "lab/scan/one",
        "lab/scan/two",
        "other/scan/one",
        "lab/beam/main",
        "lab/microscope/main",
        "lab/blocked/main",
        "lab/broken/main",
        "tango://localhost:10000/dserver/test/main",
    ]
    reads = []
    property_reads = []
    properties = {
        "lab/microscope/main": {
            "scan_device_address": [
                None, "tango://[invalid/lab/scan/one", "", " / ",
                " TANGO://localhost:10000/LAB/SCAN/ONE?dbase=yes ", "lab/scan/two",
            ],
            "backup_device_address": "lab/scan/one",
            "unrelated": ["other/scan/one"],
        },
        "lab/blocked/main": {"scan_device_address": ["lab/scan/one"]},
    }

    class FakeDb:
        def get_device_exported(self, pattern):
            return type("Result", (), {"value_string": names})()

        def get_device_property_list(self, name, pattern):
            property_reads.append(name)
            assert pattern == "*_device_address"
            if name == "lab/broken/main":
                raise RuntimeError("database unavailable")
            if name == "lab/beam/main":
                return ["camera_device_address"]
            return list(properties.get(name, {}))

        def get_device_property(self, name, keys):
            if name == "lab/beam/main":
                raise RuntimeError("property unavailable")
            return properties[name]

    class FakeProxy:
        def __init__(self, name):
            self.name = name

        def set_timeout_millis(self, millis):
            assert millis == COMMAND_TIMEOUT_MILLIS

        def info(self):
            if self.name == "lab/broken/main":
                raise RuntimeError("offline")
            cls = "Scan" if "/scan/" in self.name or "/beam/" in self.name else (
                "Blocked" if "/blocked/" in self.name else "Microscope"
            )
            return type("Info", (), {"dev_class": cls})()

        def read_attribute(self, name):
            reads.append((self.name, name))
            if self.name != "lab/microscope/main":
                raise RuntimeError("attribute missing")
            return type("Attribute", (), {"value": "STEM"})()

        def command_list_query(self):
            return [type("Command", (), {
                "cmd_name": name,
                "in_type": tango.CmdArgType.DevVoid,
                "out_type": tango.CmdArgType.DevString,
                "in_type_desc": "",
                "out_type_desc": "",
            })() for name in ("Acquire", "Status")]

        def Acquire(self):
            return self.name

        def Status(self):
            return self.name

    monkeypatch.setattr("asyncroscopy.mcp.mcp_server.Database", lambda host, port: FakeDb())
    monkeypatch.setattr("asyncroscopy.mcp.mcp_server.DeviceProxy", FakeProxy)
    server = MCPServer(
        "test", "localhost", 1234,
        **mcp_kwargs(blocked_classes=["blocked"], blocked_functions={"*": ["Status"]}),
        verbose=False,
    )
    return server, reads, property_reads


def test_discovery_metadata_and_multiple_devices_over_mcp(discovery_server):
    server, reads, property_reads = discovery_server
    server.setup(print_summary=False)

    async def check_client():
        async with Client(server.mcp) as client:
            tools = {tool.name: tool for tool in await client.list_tools()}
            assert set(tools) == {
                "get_data_from_key", "list_devices", "Microscope_Acquire",
                "Scan_scan_one_Acquire", "Scan_scan_two_Acquire", "Scan_scan_one_Acquire_2",
                "Scan_beam_Acquire",
            }
            expected = {
                "Scan_scan_one_Acquire": ("lab/scan/one", ["lab/blocked/main", "lab/microscope/main"]),
                "Scan_scan_two_Acquire": ("lab/scan/two", ["lab/microscope/main"]),
                "Scan_scan_one_Acquire_2": ("other/scan/one", []),
                "Scan_beam_Acquire": ("lab/beam/main", []),
                "Microscope_Acquire": ("lab/microscope/main", []),
            }
            for name, (device, used_by) in expected.items():
                metadata = tools[name].meta["asyncroscopy"]
                assert metadata == {
                    "device": device,
                    "device_class": "Microscope" if device == "lab/microscope/main" else "Scan",
                    "command": "Acquire",
                    "instrument_type": "STEM" if device == "lab/microscope/main" else None,
                    "used_by": used_by,
                }
                result = await client.call_tool(name, {})
                assert result.structured_content == {"result": device}
            assert not (tools["list_devices"].meta or {}).get("asyncroscopy")

    asyncio.run(check_client())
    assert sorted(reads) == sorted((name, "instrument_type") for name in (
        "lab/scan/one", "lab/scan/two", "other/scan/one", "lab/beam/main", "lab/microscope/main"
    ))
    assert len(property_reads) == 7


def test_metadata_is_read_once_for_multiple_commands(discovery_server):
    server, reads, _ = discovery_server
    server.blocked_functions = {}
    server.setup(print_summary=False)
    tools = asyncio.run(server.mcp.list_tools())
    microscope_tools = [tool for tool in tools if tool.name.startswith("Microscope_")]
    assert {tool.name for tool in microscope_tools} == {"Microscope_Acquire", "Microscope_Status"}
    assert all(tool.meta["asyncroscopy"]["instrument_type"] == "STEM" for tool in microscope_tools)
    assert reads.count(("lab/microscope/main", "instrument_type")) == 1


@pytest.mark.parametrize("allowed", ["Acquire", "Microscope.Acquire", "Other.Acquire"])
def test_allowlist_matches_command_suffix_across_classes(discovery_server, allowed):
    server, _, _ = discovery_server
    server.include_only_functions = [allowed]
    server.setup(print_summary=False)
    tools = asyncio.run(server.mcp.list_tools())
    assert {tool.name for tool in tools} == {
        "get_data_from_key", "list_devices", "Microscope_Acquire", "Scan_beam_Acquire",
        "Scan_scan_one_Acquire", "Scan_scan_one_Acquire_2", "Scan_scan_two_Acquire",
    }


@pytest.mark.parametrize("address, expected", [
    (" LAB/SCAN/ONE/ ", "lab/scan/one"),
    ("TANGO://localhost:10000/LAB/SCAN/ONE#dbase=no", "lab/scan/one"),
    ("tango://[invalid/lab/scan/one", ""),
    ("tango://localhost:10000/", ""),
    (None, ""),
])
def test_normalize_device_name(address, expected):
    assert MCPServer._normalize_device_name(address) == expected


def test_allowlist_excludes_unmatched_commands(discovery_server):
    server, _, _ = discovery_server
    server.include_only_functions = ["Other.Missing"]
    server.setup(print_summary=False)
    tools = asyncio.run(server.mcp.list_tools())
    assert {tool.name for tool in tools} == {"get_data_from_key", "list_devices"}


def test_class_blocklist_filters_each_device(discovery_server):
    server, _, _ = discovery_server
    server.blocked_functions = {"Scan": ["Acquire", "Status"]}
    server.setup(print_summary=False)
    tools = asyncio.run(server.mcp.list_tools())
    assert {tool.name for tool in tools} == {
        "get_data_from_key", "list_devices", "Microscope_Acquire", "Microscope_Status"
    }


@pytest.fixture
def multi_microscope_server(monkeypatch):
    devices = {
        "lab/stem/one": "STEMMicroscope",
        "lab/stem/two": "STEMMicroscope",
        "lab/spm/main": "SPMMicroscope",
        "lab/scan/one": "SCAN",
        "lab/scan/two": "SCAN",
    }
    commands = {
        "STEMMicroscope": ("Connect", "Disconnect", "GetStatus"),
        "SPMMicroscope": ("Connect", "Disconnect", "GetStatus"),
        "SCAN": ("ReadScan",),
    }
    proxies = []

    class FakeDb:
        configured = list(devices)
        properties = {
            "lab/stem/one": {"scan_device_address": ["TANGO://localhost:10000/LAB/SCAN/ONE"]},
            "lab/stem/two": {"scan_device_address": ["lab/scan/two"]},
            "lab/stem/offline": {"scan_device_address": ["lab/scan/one"]},
        }

        def get_device_exported(self, pattern):
            assert pattern == "*"
            return SimpleNamespace(value_string=list(devices))

        def get_device_name(self, server, device_class):
            assert (server, device_class) == ("*", "*")
            return self.configured

        def get_device_property_list(self, name, pattern):
            assert pattern == "*_device_address"
            return list(self.properties.get(name, {}))

        def get_device_property(self, name, keys):
            return self.properties[name]

    class FakeProxy:
        def __init__(self, name):
            proxies.append(name)
            self.name = name
            self.device_class = devices[name]

        def set_timeout_millis(self, millis):
            pass

        def info(self):
            return SimpleNamespace(dev_class=self.device_class)

        def read_attribute(self, name):
            if self.device_class == "SCAN":
                raise RuntimeError("no instrument type")
            return SimpleNamespace(value="STEM" if self.device_class == "STEMMicroscope" else "SPM")

        def command_list_query(self):
            return [SimpleNamespace(
                cmd_name=name, in_type=tango.CmdArgType.DevVoid,
                out_type=tango.CmdArgType.DevString, in_type_desc="", out_type_desc="",
            ) for name in commands[self.device_class]]

        def __getattr__(self, name):
            if name not in commands[self.device_class]:
                raise AttributeError(name)
            return lambda: f"{self.name}:{name}"

    db = FakeDb()
    monkeypatch.setattr("asyncroscopy.mcp.mcp_server.Database", lambda host, port: db)
    monkeypatch.setattr("asyncroscopy.mcp.mcp_server.DeviceProxy", FakeProxy)
    server = MCPServer("test", "localhost", 1234, **mcp_kwargs(), verbose=False)
    return server, db, proxies


def test_different_microscope_classes_expose_same_base_commands(multi_microscope_server):
    server, _, _ = multi_microscope_server
    server.setup(print_summary=False)

    async def check():
        async with Client(server.mcp) as client:
            tools = await client.list_tools()
            for command in ("Connect", "Disconnect", "GetStatus"):
                matching = [tool for tool in tools if (tool.meta or {}).get("asyncroscopy", {}).get("command") == command]
                assert len(matching) == 3
                assert len({tool.name for tool in matching}) == 3
                assert {tool.meta["asyncroscopy"]["device_class"] for tool in matching} == {
                    "STEMMicroscope", "SPMMicroscope"
                }
                assert {tool.meta["asyncroscopy"]["instrument_type"] for tool in matching} == {"STEM", "SPM"}

    asyncio.run(check())


def test_same_class_microscopes_keep_and_route_all_commands(multi_microscope_server):
    server, _, _ = multi_microscope_server
    server.setup(print_summary=False)

    async def check():
        async with Client(server.mcp) as client:
            tools = await client.list_tools()
            for device in ("lab/stem/one", "lab/stem/two"):
                own_tools = [tool for tool in tools if (tool.meta or {}).get("asyncroscopy", {}).get("device") == device]
                assert {tool.meta["asyncroscopy"]["command"] for tool in own_tools} == {
                    "Connect", "Disconnect", "GetStatus"
                }
                for tool in own_tools:
                    command = tool.meta["asyncroscopy"]["command"]
                    result = await client.call_tool(tool.name, {})
                    assert result.structured_content == {"result": f"{device}:{command}"}

    asyncio.run(check())


def test_scan_devices_identify_their_own_microscope(multi_microscope_server):
    server, _, _ = multi_microscope_server
    server.setup(print_summary=False)
    tools = asyncio.run(server.mcp.list_tools())
    scan_metadata = {
        tool.meta["asyncroscopy"]["device"]: tool.meta["asyncroscopy"]
        for tool in tools
        if (tool.meta or {}).get("asyncroscopy", {}).get("device_class") == "SCAN"
    }
    assert {device: metadata["used_by"] for device, metadata in scan_metadata.items()} == {
        "lab/scan/one": ["lab/stem/one"],
        "lab/scan/two": ["lab/stem/two"],
    }


def test_nonexported_instrument_contributes_dependencies_but_no_tools(multi_microscope_server):
    server, db, proxies = multi_microscope_server
    db.configured = ["lab/stem/offline"]
    server.setup(print_summary=False)
    tools = asyncio.run(server.mcp.list_tools())
    metadata = [(tool.meta or {}).get("asyncroscopy") for tool in tools]
    scan = next(item for item in metadata if item and item["device"] == "lab/scan/one")
    assert scan["used_by"] == ["lab/stem/offline", "lab/stem/one"]
    assert all(not item or item["device"] != "lab/stem/offline" for item in metadata)
    assert "lab/stem/offline" not in proxies


def test_configured_device_list_failure_falls_back_to_exported(multi_microscope_server, monkeypatch):
    server, db, _ = multi_microscope_server

    def fail(*args):
        raise RuntimeError("database enumeration unavailable")

    monkeypatch.setattr(db, "get_device_name", fail)
    server.setup(print_summary=False)
    tools = asyncio.run(server.mcp.list_tools())
    scan = next(tool.meta["asyncroscopy"] for tool in tools
                if (tool.meta or {}).get("asyncroscopy", {}).get("device") == "lab/scan/one")
    assert scan["used_by"] == ["lab/stem/one"]


class TestMCPCommandTimeout:
    def test_find_tools_raises_proxy_timeout_above_tango_default(self, monkeypatch) -> None:
        class FakeDb:
            def get_device_exported(self, pattern):
                return type("Result", (), {"value_string": ["asyncroscopy/twin/default"]})()

        timeouts = []

        class FakeProxy:
            def __init__(self, name):
                self.name = name

            def set_timeout_millis(self, millis):
                timeouts.append(millis)

            def info(self):
                return type("Info", (), {"dev_class": "Twin"})()

            def command_list_query(self):
                return []

        monkeypatch.setattr("asyncroscopy.mcp.mcp_server.Database", lambda host, port: FakeDb())
        monkeypatch.setattr("asyncroscopy.mcp.mcp_server.DeviceProxy", FakeProxy)

        server = MCPServer("test", "localhost", 1234, **mcp_kwargs(), verbose=False)
        server._find_tools()

        assert timeouts == [COMMAND_TIMEOUT_MILLIS]
        assert COMMAND_TIMEOUT_MILLIS > 3000


class TestMCPSpectrumPreview:
    png_magic = b"\x89PNG\r\n\x1a\n"

    def test_spectrum_png_labeled_and_unlabeled(self) -> None:
        labeled = MCPServer._spectrum_to_png_bytes(
            np.array([0.5, 0.3, 0.2]), ["Au", "Pt", "Fe"]
        )
        unlabeled = MCPServer._spectrum_to_png_bytes(np.arange(64, dtype=np.float64))

        assert labeled[: len(self.png_magic)] == self.png_magic
        assert unlabeled[: len(self.png_magic)] == self.png_magic

    def test_element_labels_parse_json_and_reject_malformed(self) -> None:
        assert MCPServer._element_labels({"elements": '["Au", "Pt"]'}) == ["Au", "Pt"]
        assert MCPServer._element_labels({"elements": ["Fe"]}) == ["Fe"]
        assert MCPServer._element_labels({"elements": "not json"}) is None
        assert MCPServer._element_labels({"elements": [1, 2]}) is None
        assert MCPServer._element_labels({}) is None

    @pytest.mark.parametrize("context", [
        {"acquisition_type": "spectrum", "detector": "eds"},
        {"acquisition_type": "spectrum", "detector": "eels"},
        {"acquisition_type": "other", "detector": "camera"},
        {},
    ])
    def test_standard_energy_calibration_is_generic(self, context):
        metadata = {
            **context, "offset": -5.0, "dispersion": 0.25,
            "energy_units": "eV", "dispersion_units": "eV/channel",
        }
        assert MCPServer._energy_calibration(metadata) == (-5.0, 0.25)

    @pytest.mark.parametrize("missing", ["offset", "dispersion", "energy_units", "dispersion_units"])
    def test_missing_calibration_fields_are_rejected(self, missing):
        metadata = {"offset": 1, "dispersion": 2, "energy_units": "eV", "dispersion_units": "eV/channel"}
        del metadata[missing]
        assert MCPServer._energy_calibration(metadata) is None

    @pytest.mark.parametrize("overrides", [
        {"energy_units": "keV"},
        {"dispersion_units": "keV/channel"},
        {"offset": float("nan")},
        {"dispersion": float("inf")},
        {"dispersion": 0},
        {"dispersion": -1},
        {"offset": True},
    ])
    def test_invalid_calibration_is_rejected(self, overrides):
        metadata = {"offset": 1, "dispersion": 2, "energy_units": "eV", "dispersion_units": "eV/channel"}
        metadata.update(overrides)
        assert MCPServer._energy_calibration(metadata) is None

    def test_plot_uses_energy_channels_and_element_labels(self, monkeypatch):
        from matplotlib.axes import Axes

        calls = []
        original_plot, original_bar, original_xlabel = Axes.plot, Axes.bar, Axes.set_xlabel

        def plot(axes, x, y, *args, **kwargs):
            calls.append(("plot", np.asarray(x).copy()))
            return original_plot(axes, x, y, *args, **kwargs)

        def bar(axes, x, height, *args, **kwargs):
            calls.append(("bar", np.asarray(x).copy()))
            return original_bar(axes, x, height, *args, **kwargs)

        def xlabel(axes, label, *args, **kwargs):
            calls.append(("xlabel", label))
            return original_xlabel(axes, label, *args, **kwargs)

        monkeypatch.setattr(Axes, "plot", plot)
        monkeypatch.setattr(Axes, "bar", bar)
        monkeypatch.setattr(Axes, "set_xlabel", xlabel)
        values = np.array([3, 2, 1])
        MCPServer._spectrum_to_png_bytes(values, calibration=(-5, 0.25))
        np.testing.assert_allclose(calls[0][1], [-5, -4.75, -4.5])
        assert ("xlabel", "energy (eV)") in calls
        calls.clear()
        MCPServer._spectrum_to_png_bytes(values)
        np.testing.assert_array_equal(calls[0][1], [0, 1, 2])
        assert ("xlabel", "channel") in calls
        calls.clear()
        MCPServer._spectrum_to_png_bytes(values, calibration=(1e308, 1e308))
        np.testing.assert_array_equal(calls[0][1], [0, 1, 2])
        assert ("xlabel", "channel") in calls
        calls.clear()
        MCPServer._spectrum_to_png_bytes(values, ["Au", "Pt", "Fe"], (-5, 0.25))
        assert calls[0][0] == "bar"
        assert ("xlabel", "element") in calls

    def test_preview_uses_written_autoscript_calibration(self, tmp_path, monkeypatch):
        import h5py
        from asyncroscopy.data.data_writer import save_acquisition_hdf5

        path = tmp_path / "spectrum.h5"
        attrs = {"offset": 20.0, "dispersion": 5.0, "energy_units": "eV", "dispersion_units": "eV/channel"}
        save_acquisition_hdf5(path, [{"name": "spectrum", "source": np.arange(3), "attrs": attrs}])
        with h5py.File(path, "r") as h5:
            dset = h5["spectrum"]
            leaf = SimpleNamespace(read=lambda: dset[()], metadata=dict(dset.attrs))
            server = MCPServer.__new__(MCPServer)
            server.verbose = False
            monkeypatch.setattr(server, "_resolve_tiled_node", lambda key: {"spectrum": leaf})
            original = server._spectrum_to_png_bytes
            calls = []

            def render(values, labels, calibration):
                calls.append(calibration)
                return original(values, labels, calibration)

            monkeypatch.setattr(server, "_spectrum_to_png_bytes", render)
            image, error = server._fetch_spectrum_preview(path.name)
            assert error is None and image is not None
            assert calls == [(20.0, 5.0)]

    def test_acquire_spectrum_result_gains_png_preview(self, monkeypatch) -> None:
        monkeypatch.setattr("asyncroscopy.mcp.mcp_server.Database", lambda host, port: None)

        class FakeSpectrum:
            metadata = {"elements": json.dumps(["Au", "Pt", "Fe"])}

            def read(self):
                return np.array([0.5, 0.3, 0.2])

        class FakeContainer(dict):
            metadata: dict = {}

        node = FakeContainer(spectrum=FakeSpectrum())

        class FakeDataProxy:
            def get_config(self):
                return json.dumps({"uri": "http://microscope:9091"})

        monkeypatch.setattr(
            "asyncroscopy.mcp.mcp_server.DeviceProxy", lambda address: FakeDataProxy()
        )
        monkeypatch.setattr(
            "asyncroscopy.mcp.mcp_server.from_uri", lambda uri: {"spectrum_eds.h5": node}
        )

        server = MCPServer("test", "localhost", 1234, **mcp_kwargs(), verbose=False)
        result = server._augment_with_preview(SPECTRUM_KEY, "spectrum_eds.h5")

        assert isinstance(result, ToolResult)
        assert result.structured_content == {"result": "spectrum_eds.h5"}
        image_blocks = [
            block for block in result.content if getattr(block, "type", "") == "image"
        ]
        assert len(image_blocks) == 1
        assert base64.b64decode(image_blocks[0].data)[: len(self.png_magic)] == self.png_magic

    def test_spectrum_preview_failure_names_the_reason(self, monkeypatch) -> None:
        monkeypatch.setattr("asyncroscopy.mcp.mcp_server.Database", lambda host, port: None)

        class FakeContainer(dict):
            metadata: dict = {}

        class FakeDataProxy:
            def get_config(self):
                return json.dumps({"uri": "http://microscope:9091"})

        monkeypatch.setattr(
            "asyncroscopy.mcp.mcp_server.DeviceProxy", lambda address: FakeDataProxy()
        )
        monkeypatch.setattr(
            "asyncroscopy.mcp.mcp_server.from_uri",
            lambda uri: {"spectrum_eds.h5": FakeContainer()},
        )

        server = MCPServer("test", "localhost", 1234, **mcp_kwargs(), verbose=False)
        result = server._augment_with_preview(SPECTRUM_KEY, "spectrum_eds.h5")

        assert isinstance(result, ToolResult)
        assert result.structured_content == {"result": "spectrum_eds.h5"}
        texts = [getattr(block, "text", "") for block in result.content]
        assert any("image preview unavailable" in text for text in texts)
        assert any("no 1D dataset" in text for text in texts)

    def test_unrelated_commands_keep_plain_results(self, monkeypatch) -> None:
        monkeypatch.setattr("asyncroscopy.mcp.mcp_server.Database", lambda host, port: None)

        server = MCPServer("test", "localhost", 1234, **mcp_kwargs(), verbose=False)

        assert server._augment_with_preview("", "[0.0,0.0]") == "[0.0,0.0]"
        assert server._augment_with_preview(SPECTRUM_KEY, "") == ""
        assert server._augment_with_preview(SPECTRUM_KEY, 42) == 42

    def test_acquisition_commands_declare_what_their_key_holds(self, twin_proxy) -> None:
        assert twin_proxy.command_query("acquire_scanned_image").out_type_desc == IMAGE_KEY
        assert twin_proxy.command_query("acquire_camera_image").out_type_desc == IMAGE_KEY
        assert twin_proxy.command_query("acquire_spectrum").out_type_desc == SPECTRUM_KEY


class TestMCPPreviewDetection:
    """Test suite for previews of acquired Tiled items."""

    @staticmethod
    def _server(monkeypatch, nodes: dict):
        class FakeDataProxy:
            calls = 0

            def get_config(self):
                FakeDataProxy.calls += 1
                return json.dumps({"uri": "http://microscope:9091"})

        class Leaf:
            metadata: dict = {}

            def __init__(self, array):
                self._array = array

            def read(self):
                return self._array

        monkeypatch.setattr("asyncroscopy.mcp.mcp_server.Database", lambda host, port: None)
        monkeypatch.setattr(
            "asyncroscopy.mcp.mcp_server.DeviceProxy", lambda address: FakeDataProxy()
        )
        monkeypatch.setattr(
            "asyncroscopy.mcp.mcp_server.from_uri",
            lambda uri: {key: Leaf(arr) for key, arr in nodes.items()},
        )
        return MCPServer("test", "localhost", 1234, **mcp_kwargs(), verbose=False), FakeDataProxy

    def test_new_command_name_with_2d_key_gets_image_preview(self, monkeypatch) -> None:
        server, _ = self._server(monkeypatch, {"img.h5": np.arange(16.0).reshape(4, 4)})

        result = server._augment_with_preview(IMAGE_KEY, "img.h5")

        assert isinstance(result, ToolResult)
        assert [b for b in result.content if getattr(b, "type", "") == "image"]

    def test_non_key_string_skips_tiled(self, monkeypatch) -> None:
        server, proxy = self._server(monkeypatch, {})

        assert server._augment_with_preview(IMAGE_KEY, "all systems nominal") == (
            "all systems nominal"
        )
        assert proxy.calls == 0

    def test_command_without_doc_out_never_touches_tiled(self, monkeypatch) -> None:
        server, proxy = self._server(monkeypatch, {"img.h5": np.arange(16.0).reshape(4, 4)})

        assert server._augment_with_preview("", "img.h5") == "img.h5"
        assert proxy.calls == 0

    def test_3d_dataset_gets_no_preview(self, monkeypatch) -> None:
        server, _ = self._server(monkeypatch, {"cube.h5": np.zeros((2, 3, 4))})

        assert server._augment_with_preview("", "cube.h5") == "cube.h5"
        result = server._augment_with_preview(IMAGE_KEY, "cube.h5")
        assert isinstance(result, ToolResult)
        assert not [b for b in result.content if getattr(b, "type", "") == "image"]
