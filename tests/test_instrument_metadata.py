import asyncio
import json
from types import SimpleNamespace

import pytest
from fastmcp import Client

from asyncroscopy.mcp.mcp_server import MCPServer


def test_mcp_metadata_uses_real_twin_attribute(twin_proxy, monkeypatch):
    device_name = "asyncroscopy/digitaltwin/default"

    class FakeDatabase:
        def get_device_exported(self, pattern):
            return SimpleNamespace(value_string=[device_name])

        def get_device_name(self, server, device_class):
            return [device_name]

        def get_device_property_list(self, name, pattern):
            return []

    monkeypatch.setattr("asyncroscopy.mcp.mcp_server.Database", lambda host, port: FakeDatabase())
    monkeypatch.setattr("asyncroscopy.mcp.mcp_server.DeviceProxy", lambda name: twin_proxy)
    server = MCPServer(
        "test", "localhost", 1234, blocked_functions={}, blocked_classes=[],
        data_device_address="", include_only_functions=["get_defocus"], verbose=False,
    )
    server.setup(print_summary=False)

    async def check():
        async with Client(server.mcp) as client:
            tools = await client.list_tools()
            matching = [tool for tool in tools if (tool.meta or {}).get("asyncroscopy", {}).get("command") == "get_defocus"]
            assert len(matching) == 1
            assert matching[0].meta["asyncroscopy"]["instrument_type"] == "TEM"

    asyncio.run(check())


def test_twin_intensity_and_magnification_through_mcp(twin_proxy, monkeypatch):
    device_name = "asyncroscopy/digitaltwin/default"

    class FakeDatabase:
        def get_device_exported(self, pattern):
            return SimpleNamespace(value_string=[device_name])

        def get_device_name(self, server, device_class):
            return [device_name]

        def get_device_property_list(self, name, pattern):
            return []

    monkeypatch.setattr("asyncroscopy.mcp.mcp_server.Database", lambda host, port: FakeDatabase())
    monkeypatch.setattr("asyncroscopy.mcp.mcp_server.DeviceProxy", lambda name: twin_proxy)
    server = MCPServer(
        "test", "localhost", 1234, blocked_functions={}, blocked_classes=[],
        data_device_address="", include_only_functions=["set_intensity", "set_magnification", "get_parameters"],
        verbose=False,
    )
    server.setup(print_summary=False)
    before = json.loads(twin_proxy.get_parameters())

    async def check():
        async with Client(server.mcp) as client:
            tools = await client.list_tools()

            def find(command):
                return next(tool for tool in tools
                            if (tool.meta or {}).get("asyncroscopy", {}).get("device") == device_name
                            and tool.meta["asyncroscopy"]["command"] == command)

            await client.call_tool(find("set_intensity").name, {"arg": 0.4})
            await client.call_tool(find("set_magnification").name, {"arg": 44000})
            result = await client.call_tool(find("get_parameters").name, {})
            parameters = json.loads(result.structured_content["result"])
            assert parameters["intensity"] == pytest.approx(0.4)
            assert parameters["magnification"] == 46000

    try:
        asyncio.run(check())
    finally:
        twin_proxy.set_intensity(before["intensity"])
        twin_proxy.set_magnification(before["magnification"])
