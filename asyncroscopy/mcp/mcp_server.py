"""FastMCP bridge for asyncroscopy Tango devices."""

import argparse
import base64
import inspect
import io
import re
import json
import socket
import traceback
from typing import Annotated, Any, Callable
from urllib.parse import urlsplit

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image as PILImage
from pydantic import Field
from tiled.client import from_uri

from tango import Database, DeviceProxy, CommandInfo, CmdArgType
from tango.utils import (
    TO_TANGO_TYPE,
    is_array_type,
    is_scalar_type,
    is_bool_type,
    is_float_type,
    is_int_type,
    is_str_type,
)

from fastmcp import FastMCP
from fastmcp.tools import tool, Tool, ToolResult
from fastmcp.server.server import Transport
from fastmcp.utilities.types import Image as MCPImage

from asyncroscopy.data.data_reader import describe_tiled_node
from asyncroscopy.data.data_writer import IMAGE_KEY, SPECTRUM_KEY


# Tango's client default of 3000 ms is shorter than a real acquisition: the digital
# twin's first acquire_camera_image takes over 3 s cold, so the call died with
# API_DeviceTimedOut while the command kept running server-side. SciAgentGUI allows
# 60 s per MCP HTTP request, so 30 s lets slow commands finish while still failing
# inside the client's window with a readable Tango error rather than an HTTP timeout.
COMMAND_TIMEOUT_MILLIS = 30_000


class MCPServer:
    def __init__(
        self,
        name: str,
        tango_host: str,
        tango_port: int,
        blocked_functions: dict[str, list[str]],
        blocked_classes: list[str],
        data_device_address: str,
        include_only_functions: list[str] | None = None,
        verbose: bool = True,
    ):
        """
        Args:
            name (str): Display name for the MCP server instance.
            tango_host (str): Hostname of the Tango database server (e.g. "localhost").
            tango_port (int): Port of the Tango database server (e.g. 9094).
            blocked_functions: Command names to exclude, keyed by Tango class name.
                Use "*" for global blocks.
            blocked_classes: Tango device class names to skip entirely.
            data_device_address: Tango DATA device used by get_data_from_key.
            include_only_functions (list[str], optional): Command names/patterns to allow exclusively.
            verbose (bool, optional): If True, print device discovery and tool registration
                progress to stdout. Defaults to True.
        """
        self.database = Database(tango_host, tango_port)
        self.mcp = FastMCP(name)

        self.blocked_functions = {key: list(value) for key, value in blocked_functions.items()}
        self.blocked_classes = list(blocked_classes)
        self._blocked_classes_normalized = {cls_name.lower() for cls_name in self.blocked_classes}
        self.data_device_address = data_device_address
        self.include_only_functions = list(include_only_functions) if include_only_functions else []
        self.verbose = verbose
        self.tools: dict[str, dict[str, Callable]] = {}
        self._device_metadata: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _normalize_device_name(address: object) -> str:
        """Extract a lowercase Tango device name from a name or full address"""
        if not isinstance(address, str):
            return ""
        address = address.strip()
        if address.lower().startswith("tango://"):
            try:
                address = urlsplit(address).path
            except ValueError:
                return ""
        return address.strip("/").lower()

    def _is_blocked_class(self, class_name: str) -> bool:
        """Return True when a Tango class should be filtered out."""
        return class_name.lower() in self._blocked_classes_normalized

    def _list_all_devices(self) -> list[str]:
        """List all devices exported in the Tango DB."""
        devices = self.database.get_device_exported("*")
        return list(devices.value_string)

    @staticmethod
    def _is_admin_device(device_name: str) -> bool:
        """Return True for Tango admin (dserver) devices."""
        return MCPServer._normalize_device_name(device_name).startswith("dserver/")

    @tool()
    def list_devices(self) -> list[str]:
        """List available devices filtered by blocked classes."""
        all_devices = self._list_all_devices()
        available = []
        for device_name in all_devices:
            if self._is_admin_device(device_name):
                continue
            try:
                dev = DeviceProxy(device_name)
                dev_class = dev.info().dev_class
                if not self._is_blocked_class(dev_class):
                    available.append(device_name)
            except Exception:
                pass
        return available

    @tool()
    def get_data_from_key(
        self,
        key: str,
        max_values: int = 64,
        data_device_address: str | None = None,
    ) -> dict[str, Any]:
        """Read a remote DATA/Tiled key and return dataset metadata plus small previews."""
        address = data_device_address or self.data_device_address
        data = DeviceProxy(address)
        config = json.loads(data.get_config())
        uri = config.get("uri")
        if not uri:
            raise RuntimeError(f"DATA device {address!r} did not provide a Tiled URI")

        client = from_uri(uri)
        try:
            node = client[key]
        except KeyError as exc:
            raise FileNotFoundError(
                f"Could not resolve data key {key!r} from Tiled server {uri!r}"
            ) from exc

        return describe_tiled_node(key, uri, node, max_values=max_values)

    @staticmethod
    def _find_first_2d_array(node: Any, prefer_key: str | None = None) -> np.ndarray | None:
        """Recursively search a Tiled node for the first readable 2D dataset.

        Acquisition writers (see asyncroscopy/data/data_writer.py) group image
        datasets under an "image/<detector>" path, so ``prefer_key`` lets callers
        check that group first before falling back to a full walk.
        """

        def search(current: Any) -> np.ndarray | None:
            read = getattr(current, "read", None)
            if callable(read):
                try:
                    array = np.asarray(read())
                except Exception:
                    return None
                return array if array.ndim == 2 else None

            keys = getattr(current, "keys", None)
            if callable(keys):
                for child_name in keys():
                    try:
                        found = search(current[child_name])
                    except Exception:
                        continue
                    if found is not None:
                        return found
            return None

        if prefer_key is not None:
            try:
                found = search(node[prefer_key])
                if found is not None:
                    return found
            except Exception:
                pass
        return search(node)

    @staticmethod
    def _array_to_png_bytes(array: np.ndarray, max_side: int = 1024) -> bytes:
        """Normalize a 2D array to 8-bit grayscale and encode it as PNG."""
        values = np.asarray(array, dtype=np.float64)
        finite = values[np.isfinite(values)]
        low, high = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
        normalized = (values - low) / (high - low) if high > low else np.zeros_like(values)
        pixels = np.clip(normalized, 0.0, 1.0)
        image = PILImage.fromarray((pixels * 255).astype(np.uint8), mode="L")
        if max(image.size) > max_side:
            scale = max_side / max(image.size)
            new_size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
            image = image.resize(new_size, PILImage.NEAREST)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()

    def _resolve_tiled_node(self, key: str) -> Any:
        """Resolve a DATA/Tiled key to its Tiled node via the DATA device's config."""
        data = DeviceProxy(self.data_device_address)
        config = json.loads(data.get_config())
        uri = config.get("uri")
        if not uri:
            raise RuntimeError("the DATA device's config carries no Tiled uri")
        return from_uri(uri)[key]

    @staticmethod
    def _find_first_1d_array(
        node: Any, prefer_key: str | None = None
    ) -> tuple[np.ndarray, dict[str, Any]] | None:
        """Recursively search a Tiled node for the first readable 1D dataset.

        Returns (array, metadata) so the caller can label the plot from the
        dataset's HDF5 attributes (see data_writer.save_acquisition, which
        stores spectra under a "spectrum" dataset name).
        """

        def search(current: Any) -> tuple[np.ndarray, dict[str, Any]] | None:
            read = getattr(current, "read", None)
            if callable(read):
                try:
                    array = np.asarray(read())
                except Exception:
                    return None
                if array.ndim != 1 or array.size == 0:
                    return None
                metadata = dict(getattr(current, "metadata", {}) or {})
                return array, metadata

            keys = getattr(current, "keys", None)
            if callable(keys):
                for child_name in keys():
                    try:
                        found = search(current[child_name])
                    except Exception:
                        continue
                    if found is not None:
                        return found
            return None

        if prefer_key is not None:
            try:
                found = search(node[prefer_key])
                if found is not None:
                    return found
            except Exception:
                pass
        return search(node)

    @staticmethod
    def _element_labels(metadata: dict[str, Any]) -> list[str] | None:
        """Extract per-channel element labels from a spectrum dataset's attrs.

        data_writer json-encodes non-scalar HDF5 attrs, so "elements" may arrive
        as a JSON string or as a list. Returns None when absent or malformed,
        in which case the preview falls back to an unlabeled channel axis.
        """
        raw = metadata.get("elements")
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except json.JSONDecodeError:
                return None
        if isinstance(raw, (list, tuple)) and raw and all(isinstance(item, str) for item in raw):
            return list(raw)
        return None

    @staticmethod
    def _energy_calibration(metadata: dict[str, Any]) -> tuple[float, float] | None:
        """Read an energy axis only when its units and calibration are available."""
        if (metadata.get("energy_units") != "eV"
                or metadata.get("dispersion_units") != "eV/channel"):
            return None
        offset = metadata.get("start_energy", metadata.get("offset"))
        dispersion = metadata.get("dispersion")
        if isinstance(offset, (bool, np.bool_)) or isinstance(dispersion, (bool, np.bool_)):
            return None
        try:
            offset, dispersion = float(offset), float(dispersion)
        except (TypeError, ValueError, OverflowError):
            return None
        if not np.isfinite(offset) or not np.isfinite(dispersion) or dispersion <= 0:
            return None
        return offset, dispersion

    @staticmethod
    def _spectrum_to_png_bytes(
        values: np.ndarray, labels: list[str] | None = None,
        calibration: tuple[float, float] | None = None,
    ) -> bytes:
        """Render a 1D spectrum as a PNG plot.

        With one label per value (the digital twin's per-element composition
        spectra) this draws a labeled bar chart; otherwise a line plot against
        calibrated energy or channel index when calibration is unavailable.
        """
        counts = np.asarray(values, dtype=np.float64)
        figure, axes = plt.subplots(figsize=(6.0, 3.5), dpi=120)
        try:
            if labels is not None and len(labels) == len(counts):
                positions = np.arange(len(counts))
                axes.bar(positions, counts)
                axes.set_xticks(positions)
                axes.set_xticklabels(labels)
                axes.set_xlabel("element")
                axes.set_ylabel("relative intensity")
            else:
                positions = np.arange(counts.size)
                if calibration is not None:
                    with np.errstate(over="ignore", invalid="ignore"):
                        energy = calibration[0] + positions * calibration[1]
                    if np.all(np.isfinite(energy)):
                        positions = energy
                    else:
                        calibration = None
                axes.plot(positions, counts, linewidth=1.0)
                axes.set_xlabel("energy (eV)" if calibration is not None else "channel")
                axes.set_ylabel("counts")
            figure.tight_layout()
            buffer = io.BytesIO()
            figure.savefig(buffer, format="png")
            return buffer.getvalue()
        finally:
            plt.close(figure)

    def _fetch_image_preview(self, key: str) -> tuple[MCPImage | None, str | None]:
        """Render the first 2D dataset under a Tiled key as a PNG: (preview, None) or (None, reason)."""
        return self._fetch_preview(key, ("image",))

    def _fetch_spectrum_preview(self, key: str) -> tuple[MCPImage | None, str | None]:
        """Render the first 1D dataset under a Tiled key as a PNG plot: (preview, None) or (None, reason)."""
        return self._fetch_preview(key, ("spectrum",))

    def _fetch_preview(
        self, key: str, kinds: tuple[str, ...] = ("image", "spectrum")
    ) -> tuple[MCPImage | None, str | None]:
        """Resolve a Tiled key once and render the first kind of dataset found, in order.

        Returns (preview, None) on success and (None, reason) on any failure
        (unreachable Tiled server, unknown key, no matching dataset).
        """
        try:
            node = self._resolve_tiled_node(key)
            if "image" in kinds:
                array = self._find_first_2d_array(node, prefer_key="image")
                if array is not None:
                    return MCPImage(data=self._array_to_png_bytes(array), format="png"), None
            if "spectrum" in kinds:
                found = self._find_first_1d_array(node, prefer_key="spectrum")
                if found is not None:
                    array, metadata = found
                    labels = self._element_labels(metadata)
                    png = self._spectrum_to_png_bytes(array, labels, self._energy_calibration(metadata))
                    return MCPImage(data=png, format="png"), None
            dims = " or ".join({"image": "2D", "spectrum": "1D"}[k] for k in kinds)
            return None, f"no {dims} dataset was found under key {key!r} in Tiled"
        except Exception as exc:
            if self.verbose:
                print(f"[preview] could not build preview for {key!r}: {exc}")
            return None, f"{type(exc).__name__}: {exc}"

    def _augment_with_preview(self, out_description: str, result: Any) -> Any:
        """Attach an inline preview to commands whose ``doc_out`` declares a Tiled key.

        Returns a ToolResult with both a text content block (the Tiled key,
        unchanged for existing callers) and an image content block, plus
        structured_content matching the tool's auto-generated {"result": str}
        output schema — a bare (text, Image) tuple would leave structured_content
        empty and fail client-side output-schema validation.
        """
        if (
            not isinstance(result, str)
            or not result
            or any(c.isspace() for c in result)
        ):
            return result
        if out_description == IMAGE_KEY:
            kinds = ("image",)
        elif out_description == SPECTRUM_KEY:
            kinds = ("spectrum",)
        else:
            return result
        preview, failure = self._fetch_preview(result, kinds)
        if preview is None:
            return ToolResult(
                content=[result, f"image preview unavailable: {failure}"],
                structured_content={"result": result},
            )
        return ToolResult(content=[result, preview], structured_content={"result": result})

    @staticmethod
    def _hdf5_attrs_to_json(attrs: Any) -> dict[str, Any]:
        return {key: MCPServer._numpy_to_python(value) for key, value in attrs.items()}

    @staticmethod
    def _tango_type_to_python(cmd_type: CmdArgType) -> Any:
        if cmd_type == CmdArgType.DevVoid:
            return type(None)
        if cmd_type == CmdArgType.DevEncoded:
            return dict

        if is_scalar_type(cmd_type):
            if is_bool_type(cmd_type):
                return bool
            if is_float_type(cmd_type):
                return float
            if is_int_type(cmd_type):
                return int
            if is_str_type(cmd_type):
                return str

            candidates = [py_type for py_type, tango_type in TO_TANGO_TYPE.items() if tango_type == cmd_type and isinstance(py_type, type)]
            if not candidates:
                return Any
            for py_type in candidates:
                if py_type.__module__ == "builtins":
                    return py_type
            return candidates[0]

        if is_array_type(cmd_type):
            if is_bool_type(cmd_type, inc_array=True):
                return list[bool]
            if is_float_type(cmd_type, inc_array=True):
                return list[float]
            if is_int_type(cmd_type, inc_array=True):
                return list[int]
            if is_str_type(cmd_type, inc_array=True):
                return list[str]
            return list

        return Any

    @staticmethod
    def _numpy_to_python(obj: Any) -> Any:
        """Recursively convert numpy types to Python types for JSON serialization."""
        if isinstance(obj, np.ndarray):
            return MCPServer._numpy_to_python(obj.tolist())
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, dict):
            return {k: MCPServer._numpy_to_python(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            conv = [MCPServer._numpy_to_python(v) for v in obj]
            return tuple(conv) if isinstance(obj, tuple) else conv
        return obj

    @staticmethod
    def _normalize_command_result(out_type: CmdArgType, result: Any) -> Any:
        """Convert Tango command output into JSON-safe data for MCP transport."""

        # Convert numpy types (including nested containers) to native Python types
        result = MCPServer._numpy_to_python(result)
        if out_type != CmdArgType.DevEncoded:
            return result

        if not isinstance(result, tuple) or len(result) != 2:
            return result

        metadata_raw, payload_raw = result
        if isinstance(metadata_raw, bytes):
            metadata_str = metadata_raw.decode("utf-8", errors="replace")
        else:
            metadata_str = str(metadata_raw)

        try:
            metadata = json.loads(metadata_str)
        except (json.JSONDecodeError, TypeError):
            metadata = metadata_str

        if isinstance(payload_raw, memoryview):
            payload_bytes = payload_raw.tobytes()
        elif isinstance(payload_raw, bytearray):
            payload_bytes = bytes(payload_raw)
        elif isinstance(payload_raw, bytes):
            payload_bytes = payload_raw
        else:
            payload_bytes = str(payload_raw).encode("utf-8")

        payload_b64 = base64.b64encode(payload_bytes).decode("ascii")
        return {
            "encoding": "base64",
            "metadata": metadata,
            "payload": payload_b64,
        }

    def _create_wrapper(
        self,
        func: Callable,
        cmd_info: CommandInfo,
        command_name: str,
        dev_class: str,
    ) -> Callable:
        """Create a wrapper function with a proper signature for a Tango command.

        Args:
            func: The raw Tango device command method
            cmd_info: The CommandInfo object from Tango
            command_name: The name of the command
            dev_class: The Tango device class name

        Returns:
            A wrapper function with a proper signature
        """

        in_type = cmd_info.in_type
        py_type = self._tango_type_to_python(in_type)
        in_desc = cmd_info.in_type_desc

        out_type = cmd_info.out_type
        py_return_type = self._tango_type_to_python(out_type)
        doc_lines = [
            f"Tango Device Class: {dev_class}",
            f"Tango Command: {command_name}",
            f"Input Type: {in_type.name}",
        ]
        if in_desc:
            doc_lines.append(f"Input Description: {in_desc}")
        doc_lines.append(f"Output Type: {out_type.name}")
        if cmd_info.out_type_desc:
            doc_lines.append(f"Output Description: {cmd_info.out_type_desc}")
        doc = "\n".join(doc_lines)

        # Get parameter name from docstring description text
        param_name = "arg"
        if in_desc:
            match = re.search(r'(?::param|@param)\s+(\w+):', in_desc)
            if match:
                param_name = match.group(1)

        if in_desc and in_desc.lower() not in (
            "uninitialised",
            "none",
            "",
            "uninitialized",
        ):
            # Sanitize description
            clean_desc = in_desc.replace("\n", " ").strip()
            arg_type = Annotated[py_type, Field(description=clean_desc)]
        else:
            arg_type = py_type

        if in_type == CmdArgType.DevVoid:
            def wrapper():
                result = func()
                normalized = self._normalize_command_result(out_type, result)
                return self._augment_with_preview(cmd_info.out_type_desc, normalized)

            params = []
            
        elif py_type is dict:
            # For commands taking a dictionary (like DevEncoded), allow arbitrary keyword arguments.
            def wrapper(**kwargs):
                if "arg" in kwargs and len(kwargs) == 1 and isinstance(kwargs["arg"], dict):
                    arg_input = kwargs["arg"]
                else:
                    arg_input = kwargs
                
                result = func(arg_input)
                normalized = self._normalize_command_result(out_type, result)
                return self._augment_with_preview(cmd_info.out_type_desc, normalized)

            # Use VAR_KEYWORD (**kwargs) to make Pydantic accept any incoming fields
            params = [inspect.Parameter("kwargs", inspect.Parameter.VAR_KEYWORD)]
            
        else:
            # Scalars and standard arrays
            def wrapper(*args, **kwargs):
                # Get first positional arg or parameter name out of kwargs
                arg = args[0] if args else kwargs.get(param_name)
                result = func(arg)
                normalized = self._normalize_command_result(out_type, result)
                return self._augment_with_preview(cmd_info.out_type_desc, normalized)

            params = [inspect.Parameter(param_name, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=arg_type)]

        # Build annotations, omitting VAR_KEYWORD parameters so Pydantic safely allows dynamic extra fields
        wrapper.__annotations__ = {p.name: p.annotation for p in params if p.kind != inspect.Parameter.VAR_KEYWORD}
        wrapper.__annotations__["return"] = py_return_type

        wrapper.__signature__ = inspect.Signature(parameters=params, return_annotation=py_return_type)
        wrapper.__doc__ = doc

        unique_name = f"{dev_class}_{command_name}".replace("/", "_").replace("-", "_")
        wrapper.__name__ = unique_name
        wrapper.__qualname__ = unique_name

        return wrapper

    def _find_tools(self) -> dict[str, dict[str, dict[str, tuple[Callable, CommandInfo]]]]:
        """Discover tools by querying Tango DB for devices and their commands.

        Returns a dict mapping dev_class -> device_name -> command_name -> (func, cmd_info).
        """
        devices = self._list_all_devices()
        tools: dict[str, dict[str, dict[str, tuple[Callable, CommandInfo]]]] = {}
        used_by: dict[str, set[str]] = {}
        self._device_metadata = {}

        # Read all the references to support devices from configured devices
        property_devices = {self._normalize_device_name(name): name for name in devices}
        try:
            for name in self.database.get_device_name("*", "*"):
                property_devices.setdefault(self._normalize_device_name(name), name)
        except Exception as exc:
            if self.verbose:
                print(f"Could not list configured devices; using exported devices: {exc}")

        # Create reverse reference from support devices to the devices that use them
        for device_name in property_devices.values():
            if self._is_admin_device(device_name):
                continue
            try:
                properties = list(
                    self.database.get_device_property_list(device_name, "*_device_address")
                )
                values = (
                    self.database.get_device_property(device_name, properties)
                    if properties else {}
                )
                for prop, addresses in values.items():
                    if not prop.lower().endswith("_device_address"):
                        continue
                    if isinstance(addresses, str):
                        addresses = [addresses]
                    for address in addresses or ():
                        target = self._normalize_device_name(address)
                        if target:
                            used_by.setdefault(target, set()).add(
                                self._normalize_device_name(device_name)
                            )
            except Exception as exc:
                if self.verbose:
                    print(f"Could not read device properties for {device_name}: {exc}")

        # Discover commands per device so devices of the same class don't overwrite each another
        for device_name in devices:
            if self._is_admin_device(device_name):
                continue
            try:
                dev = DeviceProxy(device_name)
                dev.set_timeout_millis(COMMAND_TIMEOUT_MILLIS)
                info = dev.info()
                dev_class = info.dev_class
            except Exception as exc:
                if self.verbose:
                    print(f"Skipping {device_name}: failed to open proxy ({exc})")
                continue

            if self._is_blocked_class(dev_class):
                continue

            # Set instrument type if it exists
            normalized_name = self._normalize_device_name(device_name)
            try:
                instrument_type = dev.read_attribute("instrument_type").value
            except Exception:
                instrument_type = None
            self._device_metadata[device_name] = {
                "device": normalized_name,
                "device_class": dev_class,
                "instrument_type": instrument_type,
                "used_by": sorted(used_by.get(normalized_name, set())),
            }

            try:
                commands = dev.command_list_query()
            except Exception as exc:
                if self.verbose:
                    print(f"Skipping {device_name}: failed to query commands ({exc})")
                continue

            # Filtering
            device_tools = tools.setdefault(dev_class, {}).setdefault(device_name, {})
            for cmd in commands:
                command_name = cmd.cmd_name
                global_blocks = self.blocked_functions.get("*", [])
                if command_name in global_blocks or f"{dev_class}.{command_name}" in global_blocks or command_name in self.blocked_functions.get(dev_class, []):
                    continue

                if self.include_only_functions:
                    allowed = (
                        command_name in self.include_only_functions
                        or f"{dev_class}.{command_name}" in self.include_only_functions
                        or any(item.endswith(f".{command_name}") for item in self.include_only_functions)
                    )
                    if not allowed:
                        continue
                try:
                    func = getattr(dev, command_name)
                except Exception as exc:
                    if self.verbose:
                        print(
                            f"Skipping {device_name}.{command_name}: "
                            f"failed to resolve command ({exc})"
                        )
                    continue
                device_tools[command_name] = (func, cmd)
        return tools

    def setup(self, print_summary: bool = True):
        """Configure tools and add them to the MCP instance.

        Args:
            print_summary: If True, print tool discovery and registration summary.
        """
        raw_tools = self._find_tools()

        wrapped_tools: dict[str, dict[str, Callable]] = {}
        registrations = []

        # Reserve special names like list_devices so that adding another class can't rename them
        classes = sorted(raw_tools, key=lambda cls: (len(raw_tools[cls]) != 1, cls))
        used_names = {"get_data_from_key", "list_devices"}
        for dev_class in classes:
            wrapped_tools[dev_class] = {}
            families = [
                self._normalize_device_name(device).split("/")[-2]
                for device in raw_tools[dev_class]
            ]
            for device_name, commands in sorted(raw_tools[dev_class].items()):
                for command_name, (func, cmd_info) in commands.items():
                    wrapped = self._create_wrapper(func, cmd_info, command_name, dev_class)

                    # Keep the original class_command name for a single device
                    # For multiple devices add the family and possibly member
                    if len(raw_tools[dev_class]) > 1:
                        family_member = self._normalize_device_name(device_name).split("/")[-2:]
                        if families.count(family_member[0]) > 1:
                            discriminator = family_member
                        else:
                            discriminator = family_member[:1]
                        name = "_".join([dev_class, *discriminator, command_name])
                        wrapped.__name__ = re.sub(r"[^a-zA-Z0-9_]", "_", name)

                    # Handle remaining name collisions with a number suffix
                    name = wrapped.__name__
                    suffix = 2
                    while wrapped.__name__ in used_names:
                        wrapped.__name__ = f"{name}_{suffix}"
                        suffix += 1
                    used_names.add(wrapped.__name__)
                    wrapped.__qualname__ = wrapped.__name__

                    # Preserve command keys for single-device classes
                    # use the unique tool name when multiple devices share a class
                    if len(raw_tools[dev_class]) == 1:
                        key = command_name
                    else:
                        key = wrapped.__name__
                    wrapped_tools[dev_class][key] = wrapped
                    metadata = {**self._device_metadata[device_name], "command": command_name}
                    registrations.append((dev_class, command_name, wrapped, metadata))

        self.tools = wrapped_tools
        if print_summary and self.verbose:
            print("Discovered tools by Tango class:")
            for dev_class in sorted(raw_tools):
                command_names = sorted(wrapped_tools[dev_class].keys())
                print(f"- {dev_class}: {len(command_names)}")
                for command_name in command_names:
                    print(f"    - {command_name}")

        native_tools = [self.get_data_from_key, self.list_devices]
        for native_tool in native_tools:
            self.mcp.add_tool(native_tool)
            if self.verbose:
                print(f"Registered native tool: {native_tool.__name__}")

        num_device_tools = 0
        for dev_class, command_name, wrapped_func, metadata in registrations:
            try:
                # MCP clients can select by device and command without parsing the tool name
                tool_obj = Tool.from_function(wrapped_func, meta={"asyncroscopy": metadata})
                self.mcp.add_tool(tool_obj)
                num_device_tools += 1
            except Exception as e:
                if self.verbose:
                    print(f"Failed to wrap {dev_class}.{command_name}: {e}")
                    traceback.print_exc()

        # Printed unconditionally (unlike the verbose summary below) so GUIs can
        # parse the final count from stdout even when quiet mode is on.
        print(f"MCP ready: {len(native_tools) + num_device_tools} tool(s) registered", flush=True)

        if print_summary and self.verbose:
            print(f"\nRegistered {len(native_tools)} native tool(s)")
            print(f"Registered {num_device_tools} Tango device command tool(s)")
            print(f"Total: {len(native_tools) + num_device_tools} tools")
            print("\nAll MCP tools available:")
            for dev_class in sorted(self.tools.keys()):
                command_names = sorted(self.tools[dev_class].keys())
                for command_name in command_names:
                    wrapped_func = self.tools[dev_class][command_name]
                    sig = inspect.signature(wrapped_func)
                    print(f"  - {dev_class}.{command_name}{sig}")
                    if wrapped_func.__doc__:
                        for line in wrapped_func.__doc__.split("\n"):
                            stripped = line.strip()
                            if stripped:
                                print(f"{stripped}")
                    print("")
                print("")

    def start(self, transport: Transport | None = None, **kwargs):
        """
        Synchronizes with Tango DB and begins serving the MCP protocol.

        Args:
            transport: Transport protocol to use ("stdio", "http", "sse", or "streamable-http").
                       Defaults to None, which uses stdio for local piping to agents.
            **kwargs: Additional keyword arguments to pass to the MCP server
        """
        self.setup()
        self.mcp.run(transport=transport, **kwargs)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--tango-host", required=True)
    parser.add_argument("--tango-port", type=int, required=True)
    parser.add_argument("--transport", required=True)
    parser.add_argument("--http-host", required=True)
    parser.add_argument("--http-port", type=int, required=True)
    parser.add_argument("--blocked-classes-json", required=True)
    parser.add_argument("--blocked-functions-json", required=True)
    parser.add_argument("--include-only-functions-json", default="[]")
    parser.add_argument("--data-device-address", required=True)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def check_port_free(host: str, port: int) -> str | None:
    """Return an error string if (host, port) cannot be bound, else None.

    Catches the common failure where a previous MCP server (possibly started
    from a different config) is still holding the port, before setup() prints
    the "MCP ready" line that GUIs parse as success.
    """
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.bind((host, port))
    except OSError as exc:
        return str(exc)
    finally:
        probe.close()
    return None


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.transport == "streamable-http":
        bind_error = check_port_free(args.http_host, args.http_port)
        if bind_error:
            # "MCP ERROR:" is parsed by startup GUIs; keep the prefix stable.
            print(
                f"MCP ERROR: http://{args.http_host}:{args.http_port} is already in use - "
                f"another MCP server is likely still running with a different config. "
                f"Stop it or choose a different port. ({bind_error})",
                flush=True,
            )
            return 1

    server = MCPServer(
        name=args.name,
        tango_host=args.tango_host,
        tango_port=args.tango_port,
        blocked_classes=json.loads(args.blocked_classes_json),
        blocked_functions=json.loads(args.blocked_functions_json),
        include_only_functions=json.loads(args.include_only_functions_json),
        data_device_address=args.data_device_address,
        verbose=not args.quiet,
    )
    if args.transport == "streamable-http":
        print(
            f"Starting {args.name} at http://{args.http_host}:{args.http_port}/mcp "
            f"for Tango DB {args.tango_host}:{args.tango_port}",
            flush=True,
        )
        server.start(transport="streamable-http", host=args.http_host, port=args.http_port)
    else:
        server.start(transport=args.transport)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
