"""Native macOS Python wrapper for ST's cx3-spider (STEVAL-EVK-U0I) + VL53L9CX."""

import ctypes
import os
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
DEFAULT_DYLIB = HERE / "libcx3_macos.dylib"

# Default VL53L9CX I2C addresses (7-bit 0x29 => 8-bit 0x52)
VL53L9_ADDR_8BIT = 0x52
VL53L9_ADDR_7BIT = 0x29

# Key VL53L9CX registers (from vl53l9_reg.h)
REG_MODEL_ID       = 0x0000
REG_ROM_REVISION   = 0x000A
REG_PATCH_REVISION = 0x000C
REG_SYSTEM_FSM     = 0x008C
REG_COMMAND_ERROR  = 0x008D
REG_FRAME_READY    = 0x008E

FSM_NAMES = {
    0: "NONE",
    1: "READY_TO_BOOT",
    2: "STANDBY",
    3: "STREAMING",
}


class _CX3SensorCfg(ctypes.Structure):
    _fields_ = [
        ("data_type", ctypes.c_uint32),
        ("lanes", ctypes.c_uint8),
        ("data_rate_bps", ctypes.c_uint32),
        ("width", ctypes.c_uint16),
        ("height", ctypes.c_uint16),
        ("pixel_clk_hz", ctypes.c_uint32),
        ("bpp", ctypes.c_uint8),
        ("i2c_khz", ctypes.c_uint8),
    ]


@dataclass
class CX3BoardInfo:
    serial: str
    board_id_hex: str
    board_id_ascii: str
    fw_version: str
    sys_clk_hz: int
    max_i2c_payload: int
    csi_data_type: int
    csi_lanes: int
    csi_width: int
    csi_height: int
    csi_bpp: int
    i2c_khz: int


class CX3Spider:
    """Native macOS USB3 control + MIPI stream wrapper for cx3-spider."""

    def __init__(self, serial: Optional[str] = None, dylib_path: Path = DEFAULT_DYLIB):
        if not Path(dylib_path).exists():
            raise FileNotFoundError(f"Missing {dylib_path} — compile cx3_macos.c first.")
        self._lib = ctypes.CDLL(str(dylib_path))
        self._bind_signatures()

        ser_arg = serial.encode("utf-8") if serial else None
        self._dev = self._lib.cx3_macos_open(ser_arg)
        if not self._dev:
            raise RuntimeError(
                "Could not open cx3-spider (0553:040A). Check USB connection and permissions."
            )

    def _bind_signatures(self):
        L = self._lib
        L.cx3_macos_open.argtypes = [ctypes.c_char_p]
        L.cx3_macos_open.restype = ctypes.c_void_p

        L.cx3_macos_close.argtypes = [ctypes.c_void_p]
        L.cx3_macos_close.restype = None

        L.cx3_macos_get_info.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        L.cx3_macos_get_info.restype = None

        L.cx3_macos_cfg_read.argtypes = [ctypes.c_void_p, ctypes.POINTER(_CX3SensorCfg)]
        L.cx3_macos_cfg_read.restype = ctypes.c_int

        L.cx3_macos_cfg_write.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint8,
            ctypes.c_uint8,
            ctypes.c_uint32,
            ctypes.c_uint16,
            ctypes.c_uint16,
            ctypes.c_uint32,
            ctypes.c_uint8,
            ctypes.c_uint8,
        ]
        L.cx3_macos_cfg_write.restype = ctypes.c_int

        L.cx3_macos_clk_read.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        L.cx3_macos_clk_read.restype = ctypes.c_int

        L.cx3_macos_clk_write.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        L.cx3_macos_clk_write.restype = ctypes.c_int

        L.cx3_macos_sensor_reset.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.cx3_macos_sensor_reset.restype = ctypes.c_int

        L.cx3_macos_gpio_read.argtypes = [
            ctypes.c_void_p, ctypes.c_uint8, ctypes.POINTER(ctypes.c_uint8)
        ]
        L.cx3_macos_gpio_read.restype = ctypes.c_int

        L.cx3_macos_gpio_write.argtypes = [ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8]
        L.cx3_macos_gpio_write.restype = ctypes.c_int

        L.cx3_macos_gpio_cfg_write.argtypes = [ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8]
        L.cx3_macos_gpio_cfg_write.restype = ctypes.c_int

        L.cx3_macos_i2c_write_read.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint8,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint16,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint16,
        ]
        L.cx3_macos_i2c_write_read.restype = ctypes.c_int

        L.cx3_macos_reg_read.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint8,
            ctypes.c_uint16,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
        ]
        L.cx3_macos_reg_read.restype = ctypes.c_int

        L.cx3_macos_reg_write.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint8,
            ctypes.c_uint16,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
        ]
        L.cx3_macos_reg_write.restype = ctypes.c_int

    def close(self):
        if getattr(self, "_dev", None):
            self._lib.cx3_macos_close(self._dev)
            self._dev = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def get_info(self) -> CX3BoardInfo:
        ser = ctypes.create_string_buffer(64)
        bid = (ctypes.c_uint8 * 8)()
        fw = (ctypes.c_uint8 * 3)()
        sys_clk = ctypes.c_uint32(0)
        max_pay = ctypes.c_uint32(0)
        self._lib.cx3_macos_get_info(
            self._dev, ser, 64, bid, fw, ctypes.byref(sys_clk), ctypes.byref(max_pay)
        )
        cfg = _CX3SensorCfg()
        self._lib.cx3_macos_cfg_read(self._dev, ctypes.byref(cfg))
        raw_id = bytes(bid)
        ascii_id = "".join(chr(b) if 32 <= b < 127 else "." for b in raw_id)
        return CX3BoardInfo(
            serial=ser.value.decode("utf-8", errors="replace"),
            board_id_hex=raw_id.hex(),
            board_id_ascii=ascii_id,
            fw_version=f"{fw[0]}.{fw[1]}.{fw[2]}",
            sys_clk_hz=int(sys_clk.value),
            max_i2c_payload=int(max_pay.value),
            csi_data_type=int(cfg.data_type),
            csi_lanes=int(cfg.lanes),
            csi_width=int(cfg.width),
            csi_height=int(cfg.height),
            csi_bpp=int(cfg.bpp),
            i2c_khz=int(cfg.i2c_khz),
        )

    def get_sensor_clock_hz(self) -> int:
        hz = ctypes.c_uint32(0)
        r = self._lib.cx3_macos_clk_read(self._dev, ctypes.byref(hz))
        if r != 0:
            raise RuntimeError(f"CLKRD failed with code {r}")
        return int(hz.value)

    def set_sensor_clock_hz(self, freq_hz: int) -> int:
        r = self._lib.cx3_macos_clk_write(self._dev, int(freq_hz))
        if r != 0:
            raise RuntimeError(f"CLKWR({freq_hz}) failed with code {r}")
        return self.get_sensor_clock_hz()

    def set_sensor_reset(self, assert_reset: bool):
        r = self._lib.cx3_macos_sensor_reset(self._dev, 1 if assert_reset else 0)
        if r != 0:
            raise RuntimeError(f"NRST({assert_reset}) failed with code {r}")

    def pulse_sensor_reset(self, low_ms: float = 10.0, settle_ms: float = 20.0):
        self.set_sensor_reset(True)
        time.sleep(low_ms / 1000.0)
        self.set_sensor_reset(False)
        time.sleep(settle_ms / 1000.0)

    def i2c_transfer(self, addr8: int, wr: bytes = b"", rd_len: int = 0) -> bytes:
        wr_arr = (ctypes.c_uint8 * len(wr))(*wr) if wr else None
        rd_arr = (ctypes.c_uint8 * rd_len)() if rd_len > 0 else None
        r = self._lib.cx3_macos_i2c_write_read(
            self._dev, addr8, wr_arr, len(wr), rd_arr, rd_len
        )
        if r != 0:
            raise OSError(f"I2C transfer to 0x{addr8:02X} failed (code {r})")
        return bytes(rd_arr) if rd_len > 0 else b""

    def scan_i2c(self, start_8bit: int = 0x08, end_8bit: int = 0xEE) -> List[int]:
        """Scan 8-bit even I2C slave addresses (1-byte and 2-byte reg index) and return ACKs."""
        found = []
        for addr8 in range(start_8bit & 0xFE, (end_8bit & 0xFE) + 1, 2):
            for probe in (b"\x00\x00", b"\x00"):
                try:
                    self.i2c_transfer(addr8, probe, 1)
                    found.append(addr8)
                    break
                except OSError:
                    pass
        return found

    def reg_read(self, reg16: int, length: int, addr8: int = VL53L9_ADDR_8BIT) -> bytes:
        out = (ctypes.c_uint8 * length)()
        r = self._lib.cx3_macos_reg_read(self._dev, addr8, reg16, out, length)
        if r != 0:
            raise OSError(f"reg_read(0x{reg16:04X}, len={length}) @ 0x{addr8:02X} failed ({r})")
        return bytes(out)

    def reg_write(self, reg16: int, data: bytes, addr8: int = VL53L9_ADDR_8BIT):
        arr = (ctypes.c_uint8 * len(data))(*data)
        r = self._lib.cx3_macos_reg_write(self._dev, addr8, reg16, arr, len(data))
        if r != 0:
            raise OSError(f"reg_write(0x{reg16:04X}, len={len(data)}) @ 0x{addr8:02X} failed ({r})")

    def reg_read8(self, reg16: int, addr8: int = VL53L9_ADDR_8BIT) -> int:
        return self.reg_read(reg16, 1, addr8)[0]

    def reg_read16_le(self, reg16: int, addr8: int = VL53L9_ADDR_8BIT) -> int:
        return struct.unpack("<H", self.reg_read(reg16, 2, addr8))[0]


def run_step2_probe():
    print("=" * 68)
    print(" Step 2: Native macOS cx3-spider Ping + VL53L9CX I2C Handshake")
    print("=" * 68)

    with CX3Spider() as cx3:
        info = cx3.get_info()
        clk_before = cx3.get_sensor_clock_hz()
        print(f"[+] Connected to cx3-spider over USB 3.0!")
        print(f"    Serial          : {info.serial}")
        print(f"    CX3 Board ID    : {info.board_id_hex} ('{info.board_id_ascii}')")
        print(f"    CX3 FW Version  : {info.fw_version}")
        print(f"    CX3 SysClk      : {info.sys_clk_hz / 1e6:.2f} MHz")
        print(f"    Max I2C Burst   : {info.max_i2c_payload} bytes")
        print(
            f"    Current CSI Cfg : dt=0x{info.csi_data_type:02X}, {info.csi_lanes} lanes, "
            f"{info.csi_width}x{info.csi_height} @ {info.csi_bpp} bpp, I2C={info.i2c_khz} kHz"
        )
        print(f"    Sensor ExtClk   : {clk_before / 1e6:.3f} MHz (before init)")

        print("\n[1/3] Enabling ~12 MHz sensor clock and pulsing XSHUT/NRST ...")
        actual_clk = cx3.set_sensor_clock_hz(12_000_000)
        print(f"    Sensor ExtClk   : {actual_clk} Hz ({actual_clk / 1e6:.4f} MHz)")
        cx3.pulse_sensor_reset(low_ms=10.0, settle_ms=25.0)

        print("\n[2/3] Scanning I2C bus behind cx3-spider ...")
        found = cx3.scan_i2c()
        if found:
            for a8 in found:
                tag = "  <-- VL53L9CX!" if a8 == VL53L9_ADDR_8BIT else ""
                print(f"    ACK @ 8-bit 0x{a8:02X} (7-bit 0x{a8 >> 1:02X}){tag}")
        else:
            print("    No ACKs on default scan — probing GPIOs / alternate addresses ...")

        print("\n[3/3] Reading VL53L9CX registers @ 0x52 (7-bit 0x29) ...")
        rev_block = cx3.reg_read(REG_MODEL_ID, 16, VL53L9_ADDR_8BIT)
        rom_rev = cx3.reg_read(REG_ROM_REVISION, 2, VL53L9_ADDR_8BIT)
        patch_rev = cx3.reg_read(REG_PATCH_REVISION, 2, VL53L9_ADDR_8BIT)
        fsm = cx3.reg_read8(REG_SYSTEM_FSM, VL53L9_ADDR_8BIT)
        cmd_err = cx3.reg_read8(REG_COMMAND_ERROR, VL53L9_ADDR_8BIT)

        print(f"    Regs 0x0000..0F : {rev_block.hex(' ')}")
        print(f"    ROM Revision    : {rom_rev[1]}.{rom_rev[0]} (raw: 0x{rom_rev.hex()})")
        print(f"    Patch Revision  : {patch_rev[1]}.{patch_rev[0]} (raw: 0x{patch_rev.hex()})")
        print(f"    REG_SYSTEM_FSM  : {fsm} ({FSM_NAMES.get(fsm, 'UNKNOWN')})")
        print(f"    COMMAND_ERROR   : 0x{cmd_err:02X}")
        print("=" * 68)


if __name__ == "__main__":
    run_step2_probe()
