"""Record raw ToF frames while the tray holds a few small tilts with the weight resting.

The weight must NOT slide (tilts stay well below the 2.7 deg breakaway), so any change
in the reported weight position is measurement drift, not motion. The raw frames are
saved so tray_tof.py can be fixed offline.

Run with dashboard.py STOPPED and the tray EMPTY; the script tells you when to place
the weight. Writes runs/tof_tilt_<timestamp>.npz.
"""

import math
import os
import time

import numpy as np

import center_weight as cw
import dashboard as db
import friction_control as fc
import tray_tof
from iNemo_wrapper import iNemoEngine
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

TILT_DEG = 1.5
HOLD_S = 2.5
# (pitch, roll) offsets from level, in degrees
SEQUENCE = [(0, 0), (TILT_DEG, 0), (0, 0), (-TILT_DEG, 0), (0, 0),
            (0, TILT_DEG), (0, 0), (0, -TILT_DEG), (0, 0)]


def main():
    calib = fc.FrictionCalib.load()
    J_pinv = np.load(db.J_PINV_PATH)
    db._inemo = iNemoEngine(dylib_path=db.DYLIB_PATH, kappa_acc=0.3, verbose=True)
    robot = SO101Follower(SO101FollowerConfig(port=db.ROBOT_PORT, id=db.ROBOT_ID, use_degrees=True))
    robot.connect(calibrate=False)
    db.start_imu_thread()
    if not db.wait_for_imu(timeout_s=5.0):
        robot.disconnect()
        raise SystemExit("no IMU data in 5s")

    vision = tray_tof.ToFVisionThread()
    vision.start()
    time.sleep(1.5)
    if not vision.markers_ok():
        vision.stop()
        robot.disconnect()
        raise SystemExit("fewer than 3 tray markers visible to the ToF")

    imu = []
    out = None
    try:
        print("\n[Init] Running startup with an EMPTY tray ...")
        roll_offset, pitch_offset = db.startup(robot)
        tracker = fc.make_tilt_tracker(robot, J_pinv, roll_offset, pitch_offset)
        level = calib.level_rel(pitch_offset, roll_offset)
        cw.hold(tracker, level, 1.5)

        print("[Init] recording the empty-tray ToF background (3 s) ...")
        vision.start_background_capture()
        cw.hold(tracker, level, 3.0)
        print(f"[Init] ToF background from {vision.finish_background_capture()} frames.")

        print("\n>>> Place the weight in the CENTRE of the tray. The arm is holding level — safe to reach in.")
        if cw.wait_for_weight(tracker, vision, level) is None:
            raise RuntimeError("timed out waiting for the weight")
        print(">>> Weight seen. Starting in 3 s — hands clear, do not touch the tray.")
        cw.hold(tracker, level, 3.0)

        vision.start_recording()
        t0 = time.monotonic()
        for dp, dr in SEQUENCE:
            cmd = level + np.radians([dp, dr])
            print(f"  holding pitch {dp:+.1f} roll {dr:+.1f} deg from level ... {vision.status()}")
            end = time.monotonic() + HOLD_S
            while time.monotonic() < end:
                tracker.step(float(cmd[0]), float(cmd[1]))
                imu.append((time.monotonic(), dp, dr, *np.degrees(tracker.meas - level)))
                time.sleep(db.DT)
        frames = vision.stop_recording()
        os.makedirs("runs", exist_ok=True)
        out = time.strftime("runs/tof_tilt_%Y%m%d_%H%M%S.npz")
        np.savez_compressed(out, t=np.array([f[0] for f in frames]) - t0,
                            depth=np.stack([f[1] for f in frames]).astype(np.float32),
                            refl=np.stack([f[2] for f in frames]).astype(np.float32),
                            imu=np.array(imu) - np.array([t0, 0, 0, 0, 0]))
        print(f"\n[Done] {len(frames)} frames saved to {out}")
        cw.hold(tracker, level, 1.0)
    except KeyboardInterrupt:
        print("\n[Abort] Ctrl+C")
    finally:
        vision.stop()
        input("\n>>> TAKE THE WEIGHT OFF THE TRAY, then press Enter. "
              "Torque is about to be disabled and the arm will sag. ")
        db._park_and_disconnect(robot)
        if out:
            print(f"Recording: {out}")


if __name__ == "__main__":
    main()
