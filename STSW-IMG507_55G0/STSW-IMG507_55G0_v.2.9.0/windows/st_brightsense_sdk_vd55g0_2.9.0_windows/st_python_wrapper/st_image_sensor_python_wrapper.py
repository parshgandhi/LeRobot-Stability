import ctypes
import os
import numpy as np
import platform
import inspect
from pathlib import Path as _Path

def get_value_based_on_system_os(windows_value=None, linux_value=None, mac_value=None):
    system = platform.system()
    if system == "Linux":
        assert linux_value is not None, "linux_value should be set"
        return linux_value
    elif system == "Windows":
        assert windows_value is not None, "windows_value should be set"
        return windows_value
    else:
        raise SystemError(f"This is an unknown platform: {system}")

def get_lib_name(sensor_name):
    return get_value_based_on_system_os(
        windows_value=f"{sensor_name}.dll",
        linux_value=f"lib{sensor_name}.so"
    )

def find_sensor_library(module_file):
    library_dir = _Path(module_file).resolve().parent
    patterns = get_value_based_on_system_os(
        windows_value=("st_brightsense_sdk_*.dll", "st_safesense_sdk_*.dll"),
        linux_value=("libst_brightsense_sdk_*.so", "libst_safesense_sdk_*.so"),
    )
    matches = sorted({path.resolve() for pattern in patterns for path in library_dir.glob(pattern)})
    if not matches:
        raise FileNotFoundError(f"No sensor SDK library found in {library_dir}")
    if len(matches) > 1:
        raise RuntimeError(
            f"Expected exactly one sensor SDK library in {library_dir}, found: "
            f"{[path.name for path in matches]}"
        )
    library_path = matches[0]
    library_name = library_path.name
    sensor_dll_name = (
        library_name.removesuffix(".dll")
        if library_name.endswith(".dll")
        else library_name.removeprefix("lib").removesuffix(".so")
    )
    return sensor_dll_name, library_name, str(library_path)

# Defines
BITS_8 = 8
BITS_10 = 10
BITS_12 = 12
BITS_14 = 14
BITS_16 = 16
BITS_32 = 32

GPIO_0_ID = 0


class DetectedI2cDevice(ctypes.Structure):
    _fields_ = [
        ("address", ctypes.c_uint16),
        ("protocol", ctypes.c_char_p),
        ("adapter_id", ctypes.c_uint16),
    ]


class SensorDll(object):
    _instance_count = {}
    def __init__(self, lib_path, frame_decode_function=None, i2c_address=0x20, board_id=-1, name=None,
                 deserializer_i2c_address=None, serializer_i2c_address=None,
                 device_argv="I2C_ADAPTER_ID=1", deserializer_argv="I2C_ADAPTER_ID=0",
                 serializer_argv="I2C_ADAPTER_ID=0"):
        if lib_path not in SensorDll._instance_count:
            SensorDll._instance_count[lib_path] = 0
        SensorDll._instance_count[lib_path] += 1
        print(f"Instantiate {lib_path} platform {SensorDll._instance_count[lib_path]}")
        # WORKAROUND libraries can only be found in the working dir
        self._lib_directory = os.path.dirname(lib_path)
        self._sensor_dll = ctypes.cdll.LoadLibrary(lib_path)
        self.decoder = frame_decode_function
        self._frame_decode_function = None if inspect.isclass(frame_decode_function) else frame_decode_function
        self._max_frame_size = 0
        self._buffer_size = 0
        self.board_id = self.__requested_board_id__ = board_id
        self.i2c_address = i2c_address
        self.deserializer_i2c_address = deserializer_i2c_address
        self.serializer_i2c_addresses = self._normalize_i2c_addresses(serializer_i2c_address)
        self.serializer_i2c_address = self.serializer_i2c_addresses[0] if self.serializer_i2c_addresses else None
        self.device_argv = device_argv
        self.deserializer_argv = deserializer_argv
        self.serializer_argv = serializer_argv
        self.active_i2c_address = i2c_address
        self.active_device_argv = device_argv
        self.burst_size = 256  # default burst size for write burst
        self._name = name
        self.__script_builder_enable__ = False
        self.__script_builder_single__ = False
        self.__script__ = []

    def configure_decoder(self):
        """Configure the frame decoder.
        Accepts either a decode function or a decoder class/instance exposing decode_frame().
        """
        if inspect.isclass(self.decoder):
            self.decoder = self.decoder(self)
        elif hasattr(self.decoder, 'decode_frame'):
            if getattr(self.decoder, '_sensor_dll', None) == self:
                getattr(self.decoder, 'decoder_update', lambda: None)()
            else:
                getattr(self.decoder, 'decoder_init', lambda sensor_dll: None)(self)
        elif callable(self.decoder):
            self._frame_decode_function = self.decoder
            return
        else:
            raise RuntimeError("No decoder class or function provided.")
        self._frame_decode_function = self.decoder.decode_frame

    @property
    def name(self):
        return self._name

    @property
    def sensor_dll(self):
        return self._sensor_dll

    @property
    def script_builder_enable(self):
        return self.__script_builder_enable__

    @script_builder_enable.setter
    def script_builder_enable(self, value):
        if not self.__script_builder_enable__ and bool(value):
            self.__script__ = []
        self.__script_builder_enable__ = bool(value)

    @property
    def script_builder_single(self):
        return self.__script_builder_single__

    @script_builder_single.setter
    def script_builder_single(self, value):
        self.__script_builder_single__ = bool(value)

    @staticmethod
    def _c_string(value):
        value = "" if value is None else value
        return ctypes.c_char_p(value.encode("utf8"))

    @staticmethod
    def _normalize_i2c_addresses(value):
        if value is None:
            return []
        if isinstance(value, (list, tuple)):
            return list(value)
        return [value]

    @staticmethod
    def _argv_at(value, index):
        if isinstance(value, (list, tuple)):
            if len(value) == 0:
                return ""
            return value[index] if index < len(value) else value[-1]
        return value

    @staticmethod
    def _known_i2c_device_field(known_device, field_name, field_index):
        if isinstance(known_device, dict):
            return known_device[field_name]
        if hasattr(known_device, field_name):
            return getattr(known_device, field_name)
        return known_device[field_index]

    @staticmethod
    def _known_i2c_device_items(known_devices):
        known_devices = [] if known_devices is None else known_devices
        return {
            (int(SensorDll._known_i2c_device_field(device, "address", 0)),
             str(SensorDll._known_i2c_device_field(device, "protocol", 1)).upper()):
            SensorDll._known_i2c_device_field(device, "item", 2)
            for device in known_devices
        }

    def _selected_serializer_i2c_address(self, serializer_i2c_address=None):
        selected_i2c_address = self.serializer_i2c_address if serializer_i2c_address is None else serializer_i2c_address
        if selected_i2c_address is None:
            raise ValueError("Serializer I2C address is not set")
        return selected_i2c_address

    def init_board(self):
        # Create a pointer to store the board index
        board_id_ptr = ctypes.c_int32(self.__requested_board_id__)  # Initialize pointer with requested board id
        try:
            # WORKAROUND libraries can only be found in the working dir
            initial_cwd_path = os.getcwd()
            os.chdir(self._lib_directory)
            try:
                if self.deserializer_i2c_address is None and self.serializer_i2c_address is None:
                    self._sensor_dll.init_board(ctypes.c_uint16(self.i2c_address), ctypes.byref(board_id_ptr))
                else:
                    init_board_with_serdes = getattr(self._sensor_dll, "init_board_with_serdes", None)
                    if init_board_with_serdes is None:
                        raise RuntimeError("This sensor DLL does not support SerDes initialization.")
                    deserializer_i2c_address = -1 if self.deserializer_i2c_address is None else self.deserializer_i2c_address
                    serializer_i2c_address = -1 if self.serializer_i2c_address is None else self.serializer_i2c_address
                    init_board_with_serdes(ctypes.c_uint16(self.i2c_address), ctypes.byref(board_id_ptr),
                                           ctypes.c_int32(deserializer_i2c_address), ctypes.c_int32(serializer_i2c_address),
                                           self._c_string(self.device_argv), self._c_string(self.deserializer_argv),
                                           self._c_string(self._argv_at(self.serializer_argv, 0)))
            finally:
                os.chdir(initial_cwd_path)
            if board_id_ptr.value < 0:
                # The DLL should update the board index value at pointer with the selected board's index
                # If it is still -1, then the connection failed
                raise RuntimeError("Failed to connect to the board.")
            self.board_id = board_id_ptr.value  # Store the actual board id
            for serializer_index, extra_serializer_i2c_address in enumerate(self.serializer_i2c_addresses[1:], start=1):
                self.add_serdes(extra_serializer_i2c_address, self._argv_at(self.serializer_argv, serializer_index))
        except Exception as error:
            self.board_id = -1
            raise RuntimeError(str(error)) from error
        # Set buffer size bigger than max frame size to have capture overhead margin
        self._max_frame_size = self.get_32bits_param(self._sensor_dll.get_max_frame_size)
        self._buffer_size = 1024 + self._max_frame_size * 2

    @property
    def board_type(self):
        return ["PBL", "CX3", "GPZ"][self._sensor_dll.get_board_type(self.board_id)]
    
    def get_board_serial(self):
        buf_size = 64
        buf = ctypes.create_string_buffer(buf_size)
        self._sensor_dll.get_board_serial(buf, buf_size, self.board_id)
        return buf.value.decode()

    def set_gpio(self, gpio_id, gpio_state):
        self._sensor_dll.set_gpio(ctypes.c_uint32(gpio_id), ctypes.c_uint32(gpio_state), self.board_id)

    def set_gpio_out(self, gpio_id):
        self._sensor_dll.set_gpio_out(ctypes.c_uint32(gpio_id), self.board_id)

    def set_gpio_in(self, gpio_id):
        self._sensor_dll.set_gpio_in(ctypes.c_uint32(gpio_id), self.board_id)

    def set_gpio_pwm(self, gpio_id, frequency_hz, pulse_width_s, pwm_id=1):
        self._sensor_dll.set_gpio_pwm(ctypes.c_uint32(gpio_id), ctypes.c_float(frequency_hz),
                                      ctypes.c_float(pulse_width_s), ctypes.c_uint8(pwm_id), self.board_id)
    
    def set_gpio_pwm_disable(self, gpio_id):
        self._sensor_dll.set_gpio_pwm_disable(ctypes.c_uint32(gpio_id), self.board_id)
    
    def set_ext_clk(self, ext_freq):
        self._sensor_dll.set_ext_clk(ctypes.c_uint32(ext_freq), self.board_id)

    def reset_device(self):
        self._sensor_dll.reset_device(self.board_id)

    def init_device(self, argv=None):
        device_argv = self.device_argv if argv is None else argv
        self._sensor_dll.init_device(self._c_string(device_argv), self.board_id)
        self.active_i2c_address = self.i2c_address
        self.active_device_argv = device_argv
        self._max_frame_size = self.get_32bits_param(self._sensor_dll.get_max_frame_size)
        self._buffer_size = 1024 + self._max_frame_size * 2

    def select_device(self, i2c_address=None, argv=None):
        device_i2c_address = self.i2c_address if i2c_address is None else i2c_address
        device_argv = self.device_argv if argv is None else argv
        self._sensor_dll.select_device(ctypes.c_uint16(device_i2c_address), self._c_string(device_argv), self.board_id)
        self.active_i2c_address = device_i2c_address
        self.active_device_argv = device_argv

    def scan_i2c_bus(self, start_address=0x02, end_address=0xFE, known_devices=None):
        first_address, last_address = sorted((start_address, end_address))
        first_address += first_address & 1
        scan_config_count = 5
        max_devices = max(0, (((last_address - first_address) // 2) + 1) * scan_config_count)
        device_array_type = DetectedI2cDevice * max_devices
        device_array = device_array_type()
        device_count = self._sensor_dll.scan_i2c_bus(device_array, ctypes.c_uint32(max_devices),
                                                     ctypes.c_uint16(start_address), ctypes.c_uint16(end_address),
                                                     self.board_id)
        known_device_items = self._known_i2c_device_items(known_devices)
        detected_devices = [
            {
                "address": device.address,
                "protocol": device.protocol.decode("ascii") if device.protocol is not None else None,
                "adapter_id": device.adapter_id,
                "item": known_device_items.get(
                    (device.address, (device.protocol.decode("ascii") if device.protocol is not None else "").upper()),
                    "unknown"
                ),
            }
            for device in device_array[:device_count]
        ]
        if detected_devices:
            print("\n".join([
                f"I2C address detected: 0x{device['address']:02x} using {device['protocol']} "
                f"with I2C_ADAPTER_ID={device['adapter_id']}, item={device['item']}"
                for device in detected_devices
            ]))
        return detected_devices

    def reconfigure_csi_receiver(self, lane_number, data_rate_mbps, width, height, bit_per_pixel, pixel_clock_hz):
        self._sensor_dll.configureCsiReceiver(ctypes.c_uint8(lane_number), ctypes.c_uint32(data_rate_mbps),
                                              ctypes.c_uint32(width), ctypes.c_uint32(height),
                                              ctypes.c_uint32(bit_per_pixel), ctypes.c_uint32(int(pixel_clock_hz)),
                                              self.board_id)

    def start_stream(self, i2c_address=None, argv=None):
        if i2c_address is not None or argv is not None:
            self.select_device(i2c_address, argv)
        self._sensor_dll.start_stream(self.board_id)

    def stop_stream(self, i2c_address=None, argv=None):
        if i2c_address is not None or argv is not None:
            self.select_device(i2c_address, argv)
        self._sensor_dll.stop_stream(self.board_id)

    def deinit_board(self):
        if self.board_id >= 0:
            self._sensor_dll.deinit_board(self.board_id)
        self.board_id = -1

    def set_capture_buffer_size(self, capture_buffer_size):
        self._buffer_size = capture_buffer_size
        print(
            f"Capture buffer size set to {self._buffer_size}, ({100. * capture_buffer_size / self._max_frame_size:.2f}% of max frame size)")

    def get_raw_image(self):
        assert self._buffer_size > 0, "Board is not initialized"
        capture_buffer_size = ctypes.c_uint32(self._buffer_size)
        capture_buffer = ctypes.create_string_buffer(capture_buffer_size.value)
        payload_buffer_size = ctypes.pointer(ctypes.c_uint32(0))
        payload_buffer_offset = ctypes.pointer(ctypes.c_int32(0))

        # Get the frame
        self._sensor_dll.get_raw_frame(capture_buffer, capture_buffer_size, payload_buffer_offset, payload_buffer_size,
                                       self.board_id)

        # Return the frame
        return np.frombuffer(bytes(capture_buffer[payload_buffer_offset.contents.value:]), dtype=np.uint8,
                             count=payload_buffer_size.contents.value)

    def get_image(self, width=None):
        """width parameter is only needed for VD55G5 and VDx6Gx (and derivatives) sensors"""
        assert self._frame_decode_function is not None, "Frame decode function is not set"
        return self._frame_decode_function(self.get_raw_image(), width)

    def _read_register(self, register_address, register_length_in_bits):
        if register_length_in_bits == BITS_8:
            p_uint8 = ctypes.pointer(ctypes.c_uint8(0))
            self._sensor_dll.Read8(ctypes.c_uint64(register_address), p_uint8, self.board_id)
            return p_uint8.contents.value
        elif register_length_in_bits == BITS_16:
            p_uint16 = ctypes.pointer(ctypes.c_uint16(0))
            self._sensor_dll.Read16(ctypes.c_uint64(register_address), p_uint16, self.board_id)
            return p_uint16.contents.value
        elif register_length_in_bits == BITS_32:
            p_uint32 = ctypes.pointer(ctypes.c_uint32(0))
            self._sensor_dll.Read32(ctypes.c_uint64(register_address), p_uint32, self.board_id)
            return p_uint32.contents.value
        else:
            raise ValueError("register_length_in_bits should be 8 or 16 or 32")

    def Read8(self, register_address):
        return self._read_register(register_address, 8)

    def Read16(self, register_address):
        return self._read_register(register_address, 16)

    def Read32(self, register_address):
        return self._read_register(register_address, 32)

    def ReadSerDes8(self, i2c_address, register_address):
        p_uint8 = ctypes.pointer(ctypes.c_uint8(0))
        self._sensor_dll.ReadSerDes8(ctypes.c_uint16(i2c_address), ctypes.c_uint64(register_address),
                                     p_uint8, self.board_id)
        return p_uint8.contents.value

    def add_serdes(self, i2c_address, argv="I2C_ADAPTER_ID=0"):
        self._sensor_dll.add_serdes(ctypes.c_uint16(i2c_address), self._c_string(argv), self.board_id)
        if i2c_address not in self.serializer_i2c_addresses and i2c_address != self.deserializer_i2c_address:
            self.serializer_i2c_addresses.append(i2c_address)
            if self.serializer_i2c_address is None:
                self.serializer_i2c_address = i2c_address

    def add_led_driver(self, i2c_address, protocol="V2W8", argv=""):
        self._sensor_dll.add_led_driver(
            ctypes.c_uint16(i2c_address),
            self._c_string(protocol),
            self._c_string(argv),
            self.board_id,
        )

    def ReadDeserializer8(self, register_address):
        if self.deserializer_i2c_address is None:
            raise ValueError("Deserializer I2C address is not set")
        return self.ReadSerDes8(self.deserializer_i2c_address, register_address)

    def ReadSerializer8(self, register_address, serializer_i2c_address=None):
        return self.ReadSerDes8(self._selected_serializer_i2c_address(serializer_i2c_address), register_address)

    def _write_register(self, register_address, register_value, register_length_in_bits):
        if self.__script_builder_enable__:
            if not self.__script_builder_single__:
                data_str = ",".join(["0x{:02x}".format((register_value >> shift) & 0xff) for shift in range(0, register_length_in_bits, 8)])
                line = "0x{:04x},{}".format(register_address, data_str)
                self.__script__.append(line)
            else:
                for offset in range(0, register_length_in_bits, 8):
                    value = (register_value >> offset) & 0xff
                    address = register_address + offset // 8
                    self.__script__.extend(["0x{:04x},{:02x}".format(address, value)])

        if register_length_in_bits == BITS_8:
            self._sensor_dll.Write8(ctypes.c_uint64(register_address), ctypes.c_uint8(register_value),
                                    self.board_id)
        elif register_length_in_bits == BITS_16:
            self._sensor_dll.Write16(ctypes.c_uint64(register_address), ctypes.c_uint16(register_value),
                                     self.board_id)
        elif register_length_in_bits == BITS_32:
            self._sensor_dll.Write32(ctypes.c_uint64(register_address), ctypes.c_uint32(register_value),
                                     self.board_id)
        else:
            raise ValueError("register_length_in_bits should be 8 or 16 or 32")

    def Write8(self, register_address, register_value):
        self._write_register(register_address, register_value, 8)

    def Write16(self, register_address, register_value):
        self._write_register(register_address, register_value, 16)

    def Write32(self, register_address, register_value):
        self._write_register(register_address, register_value, 32)

    def WriteSerDes8(self, i2c_address, register_address, register_value):
        self._sensor_dll.WriteSerDes8(ctypes.c_uint16(i2c_address), ctypes.c_uint64(register_address),
                                      ctypes.c_uint8(register_value), self.board_id)

    def WriteDeserializer8(self, register_address, register_value):
        if self.deserializer_i2c_address is None:
            raise ValueError("Deserializer I2C address is not set")
        self.WriteSerDes8(self.deserializer_i2c_address, register_address, register_value)

    def WriteSerializer8(self, register_address, register_value, serializer_i2c_address=None):
        self.WriteSerDes8(self._selected_serializer_i2c_address(serializer_i2c_address), register_address, register_value)

    def WriteLedDriver8(self, i2c_address, register_address, register_value):
        self._sensor_dll.WriteLedDriver8(ctypes.c_uint16(i2c_address), ctypes.c_uint64(register_address),
                                         ctypes.c_uint8(register_value), self.board_id)

    def ReadLedDriver8(self, i2c_address, register_address):
        p_uint8 = ctypes.pointer(ctypes.c_uint8(0))
        self._sensor_dll.ReadLedDriver8(ctypes.c_uint16(i2c_address), ctypes.c_uint64(register_address),
                                        p_uint8, self.board_id)
        return p_uint8.contents.value

    def Wait8(self, register_address, expected_value, timeout_in_ms, pulling_in_ms):
        self._sensor_dll.Wait8(ctypes.c_uint64(register_address), ctypes.c_uint8(expected_value),
                               ctypes.c_int64(timeout_in_ms), ctypes.c_int32(pulling_in_ms),
                               self.board_id)

    def WaitSerDes8(self, i2c_address, register_address, expected_value, timeout_in_ms, pulling_in_ms):
        self._sensor_dll.WaitSerDes8(ctypes.c_uint16(i2c_address), ctypes.c_uint64(register_address),
                                     ctypes.c_uint8(expected_value), ctypes.c_int64(timeout_in_ms),
                                     ctypes.c_int32(pulling_in_ms), self.board_id)

    def WaitDeserializer8(self, register_address, expected_value, timeout_in_ms, pulling_in_ms):
        if self.deserializer_i2c_address is None:
            raise ValueError("Deserializer I2C address is not set")
        self.WaitSerDes8(self.deserializer_i2c_address, register_address, expected_value, timeout_in_ms, pulling_in_ms)

    def WaitSerializer8(self, register_address, expected_value, timeout_in_ms, pulling_in_ms, serializer_i2c_address=None):
        self.WaitSerDes8(self._selected_serializer_i2c_address(serializer_i2c_address), register_address, expected_value, timeout_in_ms, pulling_in_ms)

    def Wait16(self, register_address, expected_value, timeout_in_ms, pulling_in_ms):
        self._sensor_dll.Wait16(ctypes.c_uint64(register_address), ctypes.c_uint16(expected_value),
                                ctypes.c_int64(timeout_in_ms), ctypes.c_int32(pulling_in_ms),
                                self.board_id)

    def Wait32(self, register_address, expected_value, timeout_in_ms, pulling_in_ms):
        self._sensor_dll.Wait32(ctypes.c_uint64(register_address), ctypes.c_uint32(expected_value),
                                ctypes.c_int64(timeout_in_ms), ctypes.c_int32(pulling_in_ms),
                                self.board_id)

    def write_burst(self, register_address, data):
        data_array_type = ctypes.c_uint8 * len(data)
        data_array = data_array_type(*data)
        if self.__script_builder_enable__ and self.__script_builder_single__:
            for offset in range(0, len(data)):
                value = data[offset]
                address = register_address + offset
                self.__script__.append("0x{:04x},0x{:02x}".format(address, value))
        elif self.__script_builder_enable__:
            addr = "0x{:04x},".format(register_address)
            data_str = ",".join(["0x{:02x}".format(byte) for byte in data])
            self.__script__.append(addr + data_str)
        self._sensor_dll.WriteBurst(ctypes.c_uint64(register_address), data_array, ctypes.c_uint64(len(data)), ctypes.c_uint32(self.burst_size), self.board_id)

    def read_burst(self, register_address, size):
        data_array_type = ctypes.c_uint8 * size
        data_array = data_array_type()
        self._sensor_dll.ReadBurst(ctypes.c_uint64(register_address), data_array, ctypes.c_uint64(size), ctypes.c_uint32(self.burst_size), self.board_id)
        return list(data_array)

    def get_16bits_param(self, dll_function):
        p_uint16 = ctypes.pointer(ctypes.c_uint16(0))
        dll_function(p_uint16, self.board_id)
        return p_uint16.contents.value

    def get_32bits_param(self, dll_function):
        p_uint32 = ctypes.pointer(ctypes.c_uint32(0))
        dll_function(p_uint32, self.board_id)
        return p_uint32.contents.value

    def load_script(self, script_path):
        string_buffer = ctypes.create_string_buffer(len(script_path) + 1)
        string_buffer.value = bytes(script_path, "utf8")
        self._sensor_dll.ExecuteScript(string_buffer, self.board_id)

    def load_binary(self, binary_file_path, start_register, burst_size):
        string_buffer = ctypes.create_string_buffer(len(binary_file_path) + 1)
        string_buffer.value = bytes(binary_file_path, "utf8")
        self._sensor_dll.load_binary(string_buffer, ctypes.c_uint64(start_register), ctypes.c_uint32(burst_size),
                                     self.board_id)

    def script_builder_export(self, export_path=None):
        if export_path is not None:
            with open(export_path, "w") as f:
                f.write("\n".join(self.__script__))
        else:
            print("\n".join(self.__script__))

    @staticmethod
    def decode_raw_10(raw10_data):

        raw10_data_flat = raw10_data.flatten()

        # Extract the 10-bit values
        byte_0 = raw10_data_flat[0::5].astype(np.uint16)
        byte_1 = raw10_data_flat[1::5].astype(np.uint16)
        byte_2 = raw10_data_flat[2::5].astype(np.uint16)
        byte_3 = raw10_data_flat[3::5].astype(np.uint16)
        byte_4 = raw10_data_flat[4::5].astype(np.uint16)

        # Combine the bytes to form the 10-bit pixel values
        pixel_0 = (byte_0 << 2) | ((byte_4 >> 0) & 0x03)
        pixel_1 = (byte_1 << 2) | ((byte_4 >> 2) & 0x03)
        pixel_2 = (byte_2 << 2) | ((byte_4 >> 4) & 0x03)
        pixel_3 = (byte_3 << 2) | ((byte_4 >> 6) & 0x03)

        # Stack the pixels into a single array
        decoded_data = np.stack((pixel_0, pixel_1, pixel_2, pixel_3), axis=-1).flatten().reshape(
            (raw10_data.shape[0], -1))

        return decoded_data

    @staticmethod
    def decode_raw_12(raw12_data):

        raw12_data_flat = raw12_data.flatten()

        # Extract the 12-bit values
        byte_0 = raw12_data_flat[0::3].astype(np.uint16)
        byte_1 = raw12_data_flat[1::3].astype(np.uint16)
        byte_2 = raw12_data_flat[2::3].astype(np.uint16)

        # Combine the bytes to form the 12-bit pixel values
        pixel_0 = (byte_0 << 4) | ((byte_2 >> 0) & 0x0F)
        pixel_1 = (byte_1 << 4) | ((byte_2 >> 4) & 0x0F)

        # Stack the pixels into a single array
        decoded_data = np.stack((pixel_0, pixel_1), axis=-1).flatten().reshape((raw12_data.shape[0], -1))

        return decoded_data

    @staticmethod
    def decode_raw_14(raw14_data):
        raw14_data_flat = raw14_data.flatten()
        if raw14_data_flat.size % 7 != 0:
            raise ValueError(f"RAW14 data length must be a multiple of 7 bytes, got {raw14_data_flat.size}")

        raw14_groups = raw14_data_flat.reshape((-1, 7)).astype(np.uint16)

        # Extract the 14-bit values: 7 bytes contain 4 pixels.
        byte_0 = raw14_groups[:, 0]
        byte_1 = raw14_groups[:, 1]
        byte_2 = raw14_groups[:, 2]
        byte_3 = raw14_groups[:, 3]
        byte_4 = raw14_groups[:, 4]
        byte_5 = raw14_groups[:, 5]
        byte_6 = raw14_groups[:, 6]

        decoded_data = np.empty(raw14_groups.shape[0] * 4, dtype=np.uint16)
        decoded_data[0::4] = (byte_0 << 6) | (byte_4 & 0x3F)
        decoded_data[1::4] = (byte_1 << 6) | ((byte_4 >> 6) & 0x03) | ((byte_5 & 0x0F) << 2)
        decoded_data[2::4] = (byte_2 << 6) | ((byte_5 >> 4) & 0x0F) | ((byte_6 & 0x03) << 4)
        decoded_data[3::4] = (byte_3 << 6) | ((byte_6 >> 2) & 0x3F)

        if raw14_data.ndim > 1:
            decoded_data = decoded_data.reshape((raw14_data.shape[0], -1))

        return decoded_data
