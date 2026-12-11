'''
General Pipetting Robot Tango Device
'''

import tango
import numpy as np

import sys
sys.path.append("/Users/lillycooper/git/asyncroscopy/asyncroscopy/instruments")

from instrument import Instrument

class Liquid_Handling_Robot(Instrument):
    """Liquid Handling robot device."""
    # ------------------------------------------------------------------
    # Instrument level Device properties — configure in Tango DB per deployment
    # ------------------------------------------------------------------
    data_device_address = tango.server.device_property(
        dtype=str,
        default_value="",
        doc="Optional Tango device address for the DATA device, e.g. 'asyncroscopy/data/default'.",
    )

    testing_mode_bool = tango.server.device_property(
        dtype=bool, 
        default_value=False,
        doc="When True - used for running tests, passed in conftest.py")
    
    # ------------------------------------------------------------------
    # Instrument Attributes
    # ------------------------------------------------------------------

    instrument_type = tango.server.attribute(
        label="Instrument Type",
        dtype=str,
        access=tango.AttrWriteType.READ,
        doc="Liquid Handling Robot",
    )

    # location_x = tango.server.attribute(
    #     label="Robot X Position",
    #     dtype=float,
    #     access=tango.AttrWriteType.READ,
    #     unit = "mm",
    #     doc="Current tip position in the X direction",
    # )

    # location_y = tango.server.attribute(
    #     label="Robot Y Position",
    #     dtype=float,
    #     access=tango.AttrWriteType.READ,
    #     unit = "mm",
    #     doc="Current tip position in the Y direction",
    # )

    # location_z = tango.server.attribute(
    #     label="Robot Z Position",
    #     dtype=float,
    #     access=tango.AttrWriteType.READ,
    #     unit = "mm",
    #     doc="Current tip position in the Z direction",
    # )

    robot_status = tango.server.attribute(
            label="",
            dtype=str,
            access=tango.AttrWriteType.READ,
            doc="",
        )

    tip_type = tango.server.attribute(
        label="Type of Liquid Handler Tip",
        dtype=str,
        access=tango.AttrWriteType.READ,
        doc="Type of tips used by the robot, specifies volume and number of channels",
    )

    max_tip_volume = tango.server.attribute(
        label="Maximum Pipette Volume",
        dtype=float,
        access=tango.AttrWriteType.READ,
        unit="uL",
        doc="Maximum volume supported by the active pipette configuration.",
    )

    has_tips = tango.server.attribute(
        label="",
        dtype=bool,
        access=tango.AttrWriteType.READ,
        doc="",
    )

    has_hardware = tango.server.attribute(
        label="",
        dtype=bool,
        access=tango.AttrWriteType.READ,
        doc="",
    )

    has_precursors = tango.server.attribute(
        label="",
        dtype=bool,
        access=tango.AttrWriteType.READ,
        doc="",
    )

    # ------------------------------------------------------------------
    # Tango attribute readers
    # ------------------------------------------------------------------

    def read_instrument_type(self) -> str:
        pass

    def read_robot_status(self) -> str:
        pass

    def read_tip_type(self) -> str:
        pass

    def read_max_tip_volume(self) -> float:
        pass

    def read_has_tips(self) -> bool:
        pass

    def read_has_hardware(self) -> bool:
        pass

    def read_has_precursors(self) -> bool:
        pass
    

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------
    def init_device(self) -> None:
        tango.server.Device.init_device(self)
        self.set_state(tango.DevState.INIT)
        # self._location = [float("nan"), float("nan"), float("nan")]
        # self._init_device_attributes()
        # try:
        #     self._connect()
        #     self.set_status("Connected to pipetting backend.")
        # except Exception as exc:
        #     self.set_state(tango.DevState.FAULT)
        #     self.set_status(f"Pipetter initialization failed: {exc}")
        #     raise

    # ------------------------------------------------------------------
    # Instrument methods
    # ------------------------------------------------------------------

    def read_instrument_type(self) -> str:
        pass


    def _init_device_attributes(self) -> None:
        """
        Initialize device-specific attributes.

        Define attributes that are specific to a particular instrument type (STEMMicroscope, SPMMicroscope, etc.).
        """
        self.read_instrument_type()
        self.read_robot_status()
        # self.location_x = self.read_location_x()
        # self.location_y = self.read_location_y()
        # self.location_z = self.read_location_z()
        self.tip_type = self.read_tip_type()
        self.max_tip_volume = self.read_max_volume()
        self.has_tips = self.read_has_tips()
        self.has_hardware = self.read_has_hardware()
        self.has_precursors = self.read_has_precursors()


    def _get_parameters(self):
        self.read_robot_status()
        self.tip_type = self.read_tip_type()
        self.max_tip_volume = self.read_max_volume()
        self.has_tips = self.read_has_tips()
        if not self.has_hardware:
            print("Hardware missing, please make sure all hardware is set up in the robot")
        if not self.has_precursors:
            print("Precursors not detected, please load initial solutions.")
        pass


    def _connect(self):
        pass

    def _disconnect(self):
        pass

    def _send_recipe(self, protocol):
        #
        pass

    # @abstractmethod
    # def _pick_up_tip(self):
    #     #pick up tip if robot does not already have tip
    #     pass

    # @abstractmethod
    # def _return_tip(self):
    #     #drop tip if robot is holding a tip
    #     pass

    # @abstractmethod
    # def _dispense(self):
    #     #dispense solution from tip
    #     pass

    # @abstractmethod
    # def _aspirate(self)
    #     #suck up solution into tip
    #     pass

    # @abstractmethod
    # def _move(self)
    #     #relocate pipette robot tip
    #     pass


    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------

    @tango.server.command
    def connect(self) -> None:
        """
        Explicitly (re)connect to liquid handling hardware. Useful after a fault.
        """
        self._connect()
        self.set_state(tango.DevState.ON)
        self.set_status("Connected to pipetting backend.")
        return 

    @tango.server.command
    def disconnect(self) -> None:
        """Disconnect from liquid handling hardware gracefully."""
        self._disconnect()
        self.set_state(tango.DevState.OFF)
        self.set_status("Disconnected from pipetting backend.")

    @tango.server.command
    def get_parameters(self):
        self._get_parameters()

    @tango.server.command
    def send_recipe(self) -> None:
        """ """
        self._send_recipe()

    # @tango.server.command
    # def pick_up_tip(self) -> None:
    #     """ """
    #     self._pick_up_tip()
    #     self.has_tip() == True


    # @tango.server.command
    # def drop_tip(self) -> None:
    #     """ """
    #     self._return_tip()
    #     self.has_tip() == False


    # @tango.server.command
    # def aspirate(self) -> None:
    #     """ """
    #     self._aspirate()

    # @tango.server.command
    # def dispense(self) -> None:
    #     """ """
    #     self._dispense()

    # @tango.server.command
    # def transfer(self) -> None:
    #     """ """
    #     self._transfer()

    # @tango.server.command
    # def move_robot(self) -> None:
    #     """ """
    #     self._move()


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

    # def _require_pipette(self) -> Any:
    #     if self._pipette is None:
    #         raise RuntimeError("The pipetting backend is not connected.")
    #     return self._pipette

    # def _require_tip(self) -> Any:
    #     pipette = self._require_pipette()
    #     if not pipette.has_tip:
    #         raise RuntimeError("This operation requires an attached pipette tip.")
    #     return pipette

    # def _run_action(self, status: str, action: Callable[[], None]) -> None:
    #     self.set_state(tango.DevState.MOVING)
    #     self.set_status(status)
    #     try:
    #         action()
    #     except Exception as exc:
    #         self.set_state(tango.DevState.FAULT)
    #         self.set_status(f"{status} failed: {exc}")
    #         raise
    #     else:
    #         self.set_state(tango.DevState.ON)
    #         self.set_status("Ready.")

    
    # def _track_location(self, location: Any | None) -> None:
    #     if location is None:
    #         return
    #     point = getattr(location, "point", None)
    #     if point is None:
    #         return
    #     try:
    #         self._location = [float(point.x), float(point.y), float(point.z)]
    #     except (AttributeError, TypeError, ValueError):
    #         pass

    
    # @staticmethod
    # def _json_payload(payload_json: str) -> dict[str, Any]:
    #     if not payload_json or not payload_json.strip():
    #         return {}
    #     payload = json.loads(payload_json)
    #     if not isinstance(payload, dict):
    #         raise ValueError("Command input must be a JSON object.")
    #     return payload

    # @staticmethod
    # def _select(payload: dict[str, Any], *keys: str) -> dict[str, Any]:
    #     return {key: payload[key] for key in keys if key in payload}

    # @staticmethod
    # def _require_keys(payload: dict[str, Any], *keys: str) -> None:
    #     missing = [key for key in keys if key not in payload]
    #     if missing:
    #         raise ValueError(f"Missing required payload field(s): {', '.join(missing)}")