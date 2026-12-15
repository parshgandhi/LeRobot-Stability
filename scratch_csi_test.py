"""Quick CSI-2/USB3 stream bring-up test. Usage: python scratch_csi_test.py [rate_bps]"""
import sys
import time

import numpy as np

from vl53l9_tof import USECASE_AR_RANGE, VL53L9Sensor

rate = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000_000
with VL53L9Sensor(usecase=USECASE_AR_RANGE, fps=30, csi_rate_bps=rate, use_csi=True) as tof:
    time.sleep(1.0)
    print("diag after 1s:", tof.stream_diag())
    ok = 0
    t0 = time.monotonic()
    for i in range(10):
        try:
            f = tof.grab(timeout_ms=1500)
        except TimeoutError as e:
            print("  grab failed:", e)
            break
        ok += 1
        v = f.depth_mm[f.valid_mask]
        print(f"  frame #{f.frame_counter} valid={v.size}/{f.depth_mm.size} "
              f"median={float(np.median(v)) if v.size else -1:.0f} mm")
    if ok:
        print(f"{ok} frames in {time.monotonic() - t0:.2f}s")
