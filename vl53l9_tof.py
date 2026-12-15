"""Native macOS VL53L9CX 3D dToF streaming driver (wraps libvl53l9_macos.dylib)."""

import ctypes
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_DYLIB = HERE / "libvl53l9_macos.dylib"

# Use-case IDs from vl53l9_utils.h
USECASE_AR_RANGE     = 0  # 54x42 (binning 2), LONG context, REGULAR power, DSS LONG
USECASE_AR_PRECISION = 1  # 54x42 (binning 2), SHORT context, ULP power, DSS SHORT
USECASE_AF_RANGE     = 2  # 24x20 (binning 4), LONG context, LOW power, DSS LONG
USECASE_AF           = 3  # 24x20 (binning 4), SHORT context, ULP power, DSS SHORT

FILTERED_DEPTH_MM = 12000.0  # ST transform marks invalid/filtered zones >= 12000.0 mm


@dataclass
class ToFFrame:
    depth_mm: np.ndarray     # float32 (H, W), perpendicular Z distance in mm (>=12000 = invalid)
    reflectance: np.ndarray  # float32 (H, W), calibrated IR reflectance (%)
    amplitude: np.ndarray    # float32 (H, W), rate-normalized IR amplitude
    confidence: np.ndarray   # float32 (H, W), per-zone confidence [0..1+]
    frame_counter: int
    temp_c: float
    timestamp_s: float

    @property
    def valid_mask(self) -> np.ndarray:
        return (self.depth_mm > 20.0) & (self.depth_mm < FILTERED_DEPTH_MM)


class VL53L9Sensor:
    """High-level VL53L9CX sensor session over cx3-spider USB 3.0."""

    def __init__(
        self,
        usecase: int = USECASE_AR_RANGE,
        fps: int = 30,
        exposure_ms: int = 0,
        csi_lanes: int = 1,
        csi_rate_bps: int = 800_000_000,
        use_csi: bool = True,
        dylib_path: Path = DEFAULT_DYLIB,
    ):
        if not Path(dylib_path).exists():
            raise FileNotFoundError(f"Missing {dylib_path}")
        self._lib = ctypes.CDLL(str(dylib_path))
        self._bind()

        err = ctypes.c_int(0)
        self._sess = self._lib.vl53l9_session_open(
            int(usecase),
            int(fps),
            int(exposure_ms),
            int(csi_lanes),
            int(csi_rate_bps),
            1 if use_csi else 0,
            ctypes.byref(err),
        )
        if not self._sess:
            raise RuntimeError(f"vl53l9_session_open failed with error code {err.value}")

        w = ctypes.c_uint16(0)
        h = ctypes.c_uint16(0)
        self._lib.vl53l9_session_get_dims(self._sess, ctypes.byref(w), ctypes.byref(h))
        self.width = int(w.value)
        self.height = int(h.value)

    def _bind(self):
        L = self._lib
        L.vl53l9_session_open.argtypes = [
            ctypes.c_int,
            ctypes.c_uint32,
            ctypes.c_uint16,
            ctypes.c_int,
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        L.vl53l9_session_open.restype = ctypes.c_void_p

        L.vl53l9_session_close.argtypes = [ctypes.c_void_p]
        L.vl53l9_session_close.restype = None

        L.vl53l9_session_get_dims.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint16),
        ]
        L.vl53l9_session_get_dims.restype = None

        L.vl53l9_session_stream_diag.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        L.vl53l9_session_stream_diag.restype = None

        L.vl53l9_session_grab.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
        L.vl53l9_session_grab.restype = ctypes.c_int

    def close(self):
        if getattr(self, "_sess", None):
            self._lib.vl53l9_session_close(self._sess)
            self._sess = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def stream_diag(self) -> Dict[str, int]:
        xf = ctypes.c_uint32(0)
        ok = ctypes.c_uint32(0)
        xlen = ctypes.c_uint32(0)
        plen = ctypes.c_uint32(0)
        flg = ctypes.c_uint16(0)
        hdr0 = ctypes.c_uint8(0)
        self._lib.vl53l9_session_stream_diag(
            self._sess,
            ctypes.byref(xf),
            ctypes.byref(ok),
            ctypes.byref(xlen),
            ctypes.byref(plen),
            ctypes.byref(flg),
            ctypes.byref(hdr0),
        )
        return {
            "xfers_rx": int(xf.value),
            "frames_ok": int(ok.value),
            "last_xfer_len": int(xlen.value),
            "last_plen": int(plen.value),
            "last_flags": int(flg.value),
            "last_hdr0": int(hdr0.value),
        }

    def grab(self, timeout_ms: int = 1000) -> ToFFrame:
        shape = (self.height, self.width)
        depth = np.empty(shape, dtype=np.float32)
        refl = np.empty(shape, dtype=np.float32)
        amp = np.empty(shape, dtype=np.float32)
        conf = np.empty(shape, dtype=np.float32)
        fc = ctypes.c_uint32(0)
        tc = ctypes.c_float(0.0)

        r = self._lib.vl53l9_session_grab(
            self._sess,
            depth.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            refl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            amp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            conf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(fc),
            ctypes.byref(tc),
            int(timeout_ms),
        )
        if r != 0:
            diag = self.stream_diag()
            raise TimeoutError(f"vl53l9_session_grab returned {r}; diag={diag}")

        return ToFFrame(
            depth_mm=depth,
            reflectance=refl,
            amplitude=amp,
            confidence=conf,
            frame_counter=int(fc.value),
            temp_c=float(tc.value),
            timestamp_s=time.monotonic(),
        )


if __name__ == "__main__":
    print("Testing VL53L9CX live stream over cx3-spider USB 3.0...")
    with VL53L9Sensor(usecase=USECASE_AR_RANGE, fps=30, use_csi=True) as tof:
        t0 = time.monotonic()
        for i in range(15):
            f = tof.grab(timeout_ms=1500)
            valid = f.depth_mm[f.valid_mask]
            med = float(np.median(valid)) if valid.size else -1.0
            mn = float(np.min(valid)) if valid.size else -1.0
            mx = float(np.max(valid)) if valid.size else -1.0
            print(
                f"  frame #{f.frame_counter:4d} | valid={valid.size:4d}/{f.depth_mm.size} | "
                f"depth min/med/max = {mn:6.1f} / {med:6.1f} / {mx:6.1f} mm | "
                f"refl med={float(np.median(f.reflectance)):5.1f}% | temp={f.temp_c:4.1f} C"
            )
        dt = time.monotonic() - t0
        print(f"Captured 15 frames in {dt:.2f}s ({15.0 / dt:.1f} FPS).")
