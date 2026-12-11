'''
Opentrons Pipetting Robot Tango Device
'''

import tango
import numpy as np

from general_pipette_robot import Liquid_Handling_Robot

from opentrons import protocol_api, execute

#import paramiko for ssh connection
from paramiko import SSHClient, RejectPolicy


### Make general instrument class, then specific subclass with defined functions
class Opentrons(Liquid_Handling_Robot):
    """Opentrons pipetting robot device."""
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
        doc="Opentrons Liquid Handling Robot",
    )

    # ------------------------------------------------------------------
    # Tango attribute readers
    # ------------------------------------------------------------------

    def read_instrument_type(self) -> str:
        name = getattr()
        return f"Opentrons liquid handling robot model: ({name})"

    def read_location_x(self) -> float:
        return self._location[0]

    def read_location_y(self) -> float:
        return self._location[1]

    def read_location_z(self) -> float:
        return self._location[2]

    # def read_tip_type(self) -> str:
    #     name = getattr(, "name", "unknown")
    #     model = getattr(, "model", "unknown")
    #     channels = getattr(, "channels", "unknown")
    #     volume = getattr(, "max_volume", "unknown")
    #     return f"{name}; model={model}; max_volume={volume} uL; channels={channels}"

    def read_has_tip(self) -> bool:
        return bool(self._require_pipette().has_tip)

    def read_max_tip_volume(self) -> float:
        return 

    def read_has_hardware(self) -> bool:
        pass

    def read_has_precursors(self) -> bool:
        pass
    
    

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------
    def init_device(self) -> None:
        super().init_device()
        try:
            self._connect(self.robot_ip, self.key_path, self.passphrase, self.timeout)
            self.set_status("Connected to pipetting backend.")
        except Exception as exc:
            self.set_state(tango.DevState.FAULT)
            self.set_status(f"Pipetter initialization failed: {exc}")
            raise

    # ------------------------------------------------------------------
    # Instrument methods
    # ------------------------------------------------------------------

    #get status
    # status is check if all components needed for protocol are present
    # all functionalities are devices

    def read_instrument_type(self) -> str:
        return "Opentrons Liquid Handling Robot"

    def _get_parameters(self):
        pass

    def _connect(robot_ip: str, 
                 key_path: str,
                 passphrase: str | None = None,
                 timeout: float = 60.0,) -> tuple[int, str, str]:
        client = SSHClient()
        client.load_system_host_keys()
        client.set_missing_host_key_policy(RejectPolicy())
        #use this to restrict key access : chmod 600 ~/.ssh/opentrons
        try:
            client.connect(
                hostname=robot_ip,
                username="root",
                key_filename=str(key_path),
                passphrase=passphrase,
                timeout=timeout,
                banner_timeout=timeout,
                auth_timeout=timeout,
                allow_agent=True,
                look_for_keys=False,
            )
        except Exception:
            client.close()
            raise

        return client

    def _load_protocol(self, protocol: protocol_api.ProtocolContext):
        protocol_name = "placeholder" #use basefile name to get
        protocol = execute.get_protocol_api("2.30")
        #must home before execute to prevent MustHomeError
        protocol.home()
        execute(protocol,
                protocol_name,
                propagate_logs= False,
                log_level = "warning",
                emit_runlog= None,
                custom_labware_paths= None,
                custom_data_paths= None,)

    def _run_protocol(self, client, protocol: protocol_api.ProtocolContext):
        command = self._load_protocol(protocol)
        _, stdout, stderr = client.exec_command(command, timeout=timeout)
        exit_code = stdout.channel.recv_exit_status()
        return exit_code, stdout.read().decode(), stderr.read().decode()

    def _disconnect(self, client):
        client.close()


    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------

    @tango.server.command
    def connect(self, robot_ip: str, key_path: str, 
                passphrase: str | None = None, timeout: float = 60.0):
        """
        Explicitly (re)connect to liquid handling hardware. Useful after a fault.
        """
        client = self._connect(robot_ip, key_path, passphrase, timeout)
        self.set_state(tango.DevState.ON)
        self.set_status("Connected to pipetting backend.")
        return client

    @tango.server.command
    def disconnect(self, client) -> None:
        """Disconnect from liquid handling hardware gracefully."""
        self._disconnect(client)
        self.set_state(tango.DevState.OFF)
        self.set_status("Disconnected from pipetting backend.")

    @tango.server.command
    def run_protocol(self, client, protocol_file: str) -> str:
        """Run a .py protocol file located on the Tango server host."""
        self.set_state(tango.DevState.RUNNING)
        self.set_status(f"Running OT-2 protocol: {protocol_file}")
        try:
            output = self._run_protocol(client, protocol_file)
        except Exception as exc:
            self.set_state(tango.DevState.FAULT)
            self.set_status(f"Protocol failed: {exc}")
            raise

        self.set_state(tango.DevState.ON)
        self.set_status(f"Protocol completed: {protocol_file}")
        return output

   