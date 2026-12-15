"""Live VL53L9 ToF preview: depth | IR reflectance | height above the tray plane.

Precision mode is the default: the tray sits at ~300-350 mm, below the 450 mm minimum
of the range ("ambient", 6-step) mode (VL53L9CX datasheet, Device ranging modes).

Keys: q = quit, s = save snapshot.

Usage: python preview_tof.py [--mode precision|range] [--i2c] [--min MM] [--max MM] [--hmax MM]
"""

import argparse
import time

import cv2
import numpy as np

from vl53l9_tof import USECASE_AR_PRECISION, USECASE_AR_RANGE, VL53L9Sensor

SCALE = 12  # 54x42 zones -> 648x504 px per panel

# ST radial_to_perp defaults for 54x42 (binning 2): focal length and optical centre in zones
FOCAL_ZONES = 2428.16 / (10.17 * 4.0)
CX, CY = 26.5, 20.5

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["precision", "range"], default="precision")
ap.add_argument("--i2c", action="store_true", help="use slow I2C readout instead of USB3 CSI stream")
ap.add_argument("--min", type=float, default=100.0, help="depth colormap near limit (mm)")
ap.add_argument("--max", type=float, default=1500.0, help="depth colormap far limit (mm)")
ap.add_argument("--hmax", type=float, default=40.0, help="height colormap top (mm above tray)")
args = ap.parse_args()


def up(img):
    return cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)


def depth_panel(f):
    d = np.clip((f.depth_mm - args.min) / (args.max - args.min), 0.0, 1.0)
    img = cv2.applyColorMap((255 * (1.0 - d)).astype(np.uint8), cv2.COLORMAP_JET)  # near = red
    img[~f.valid_mask] = 0
    return up(img)


def ir_panel(f):
    r = np.nan_to_num(f.reflectance)
    hi = max(float(np.percentile(r, 99)), 1e-3)
    return up(cv2.cvtColor((np.clip(r / hi, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR))


class TrayPlane:
    """Plane through the tray surface; refit every frame, seeded from the previous fit."""

    def __init__(self, h, w):
        v, u = np.mgrid[0:h, 0:w].astype(np.float32)
        self.rx, self.ry = (u - CX) / FOCAL_ZONES, (v - CY) / FOCAL_ZONES
        self.plane = None
        self.rng = np.random.default_rng(0)

    @staticmethod
    def _fit(Q):
        c = Q.mean(0)
        n = np.linalg.svd(Q - c, full_matrices=False)[2][-1]
        n = -n if n[2] > 0 else n  # normal points toward the sensor
        return np.r_[n, -n @ c]

    def heights(self, depth, valid):
        P = np.stack([self.rx * depth, self.ry * depth, depth], -1)
        if self.plane is not None:
            sel = valid & (np.abs(P @ self.plane[:3] + self.plane[3]) < 8)
            if sel.sum() > 150:
                self.plane = self._fit(P[sel])
            else:
                self.plane = None
        if self.plane is None:
            # seed: the tray is the surface around the middle of the view
            h, w = depth.shape
            mid = depth[h // 3:2 * h // 3, w // 3:2 * w // 3]
            ref = np.median(mid[(mid > 20) & (mid < 12000)])
            Q = P[valid & (np.abs(depth - ref) < 60)]
            if len(Q) < 50:
                return None
            best, bn = None, 0
            for _ in range(150):
                s = Q[self.rng.choice(len(Q), 3, replace=False)]
                n = np.cross(s[1] - s[0], s[2] - s[0])
                nn = np.linalg.norm(n)
                if nn < 1e-6:
                    continue
                inl = np.abs((Q - s[0]) @ (n / nn)) < 5
                if inl.sum() > bn:
                    best, bn = inl, inl.sum()
            if best is None:
                return None
            self.plane = self._fit(Q[best])
        return np.where(valid, P @ self.plane[:3] + self.plane[3], np.nan)


def height_panel(hgt):
    if hgt is None:
        return np.zeros((42 * SCALE, 54 * SCALE, 3), np.uint8)
    hh = np.nan_to_num(hgt, nan=-999)
    img = cv2.applyColorMap((np.clip((hh + 5) / (args.hmax + 5), 0, 1) * 255).astype(np.uint8),
                            cv2.COLORMAP_INFERNO)
    img[(hh < -30) | (hh > 150)] = (60, 60, 60)  # off the tray (background / arm)
    return up(img)


usecase = USECASE_AR_PRECISION if args.mode == "precision" else USECASE_AR_RANGE
with VL53L9Sensor(usecase=usecase, fps=30, use_csi=not args.i2c) as tof:
    print(f"VL53L9 {tof.width}x{tof.height} {args.mode} mode ({'I2C' if args.i2c else 'USB3 CSI'})")
    print("q = quit, s = save snapshot")
    tray = TrayPlane(tof.height, tof.width)
    t_prev, fps = time.monotonic(), 0.0
    while True:
        f = tof.grab(timeout_ms=1500)
        now = time.monotonic()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
        t_prev = now

        hgt = tray.heights(f.depth_mm, f.valid_mask)
        h, w = f.depth_mm.shape
        cy, cx = h // 2, w // 2
        center = f.depth_mm[cy - 1:cy + 2, cx - 1:cx + 2]
        center = center[(center > 20) & (center < 12000)]
        c_txt = f"{np.median(center):.0f} mm" if center.size else "--"

        panels = [depth_panel(f), ir_panel(f), height_panel(hgt)]
        for p, t in zip(panels, ("depth", "IR reflectance", f"height above tray -5..+{args.hmax:.0f} mm")):
            cv2.putText(p, t, (10, p.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        view = np.hstack(panels)
        ccx, ccy = cx * SCALE + SCALE // 2, cy * SCALE + SCALE // 2
        cv2.drawMarker(view, (ccx, ccy), (255, 255, 255), cv2.MARKER_CROSS, 20, 2)
        cv2.putText(view, f"{args.mode}  #{f.frame_counter}  {fps:4.1f} FPS  center={c_txt}  "
                          f"valid={int(f.valid_mask.sum())}/{f.depth_mm.size}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.imshow("VL53L9 depth | IR reflectance | height", view)

        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("s"):
            stamp = time.strftime("%Y%m%d_%H%M%S")
            np.savez(f"tof_{stamp}.npz", depth_mm=f.depth_mm, reflectance=f.reflectance,
                     amplitude=f.amplitude, confidence=f.confidence, mode=args.mode)
            cv2.imwrite(f"tof_{stamp}.png", view)
            print(f"saved tof_{stamp}.npz/.png")

cv2.destroyAllWindows()
