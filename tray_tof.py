"""ToF tray vision: locate the weight in tray millimetres with the VL53L9 (Step 4a).

Drop-in counterpart of tray_vision.py for the VL53L9CX time-of-flight sensor.

Pipeline, every frame on its own (precision ranging mode, 54x42 zones):
    depth       -> 3D points -> tray plane (refit each frame)
    reflectance -> bright zones lying FLAT on the plane = the 4 paper corner markers
                   (they are paper, so they have no height)
    depth       -> region standing WEIGHT_HEIGHT_MM-ish above the plane, small enough
                   to be the weight (the claw is also tall but far bigger) = the weight
    markers     -> tray frame, same convention as tray_vision.py:
                   origin at the marker-centre quad centre, +x = TL->TR, +y = TL->BL, mm

Why precision mode: the tray is ~300-350 mm away, below the 450 mm minimum of the
long-range ("ambient", 6-step) mode (VL53L9CX datasheet DS14879, Device ranging
modes). In range mode the weight read +10 mm and the paper markers +4..+12 mm; in
precision mode the weight reads +30..+35 mm and the markers -8..-2 mm.

Fixed numbers are physical measurements only: tray / marker / weight sizes come from
tray_vision.py, the weight height (30-35 mm) from the user.

Usage:
    python tray_tof.py                                   # live window (q = quit, s = snapshot)
    python tray_tof.py --headless --seconds 20 --log run.csv
    python tray_tof.py --calibrate                       # once, with the weight REMOVED
"""

import argparse
import csv
import itertools
import math
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

import tray_vision as tv

# ── Physical measurements ────────────────────────────────────────────────────
WEIGHT_HEIGHT_MM = 30.0                 # user: 30-35 mm tall
WEIGHT_MAX_DIM_MM = tv.MAX_BLOB_DIM_MM  # 35 mm, largest top-face extent (tray_vision.py)
WEIGHT_MIN_DIM_MM = 20.0                # the weight is a ~20-25 mm disc (tray_vision.py)
# Weight centre with the weight pushed against the tray rim, as read by this tracker:
# y +58.1 / -57.5 mm, x -59..-61 mm (2026-12-04). Use the smaller magnitude.
RIM_MM = 58.0

# Empty-tray height map in tray coordinates. The tray is rigidly mounted to the wrist
# (tray_vision.py), so the claw is static in the tray frame and is subtracted like the
# camera's tray_bg.png. Made with: python tray_tof.py --calibrate (weight removed).
BG_PATH = "tof_tray_bg.npz"
BG_CELL_MM = 4.0

# ── Sensor geometry (ST radial_to_perp defaults, binning 2 = 54x42) ──────────
FOCAL_ZONES = 2428.16 / (10.17 * 4.0)
CX, CY = 26.5, 20.5

# ── Marker identity ──────────────────────────────────────────────────────────
# Marker ids clockwise in the ToF image starting from the image top-left, determined
# from a top-down photo (claw at top: id0 TL, id1 TR, id2 BR, id3 BL) and the ToF
# view (claw on the right). The sensor is fixed and the tray only tilts, so this
# holds as long as the tray does not yaw by more than ~45 deg.
TOF_CLOCKWISE_IDS = [3, 0, 1, 2]
ID_TO_CORNER = {mid: name for name, mid in tv.CORNER_IDS.items()}   # 3->TL, 0->TR, 1->BR, 2->BL
MIN_MARKERS = tv.MIN_MARKERS

# First frames after start-up are noisy until ST's temporal noise reduction settles
# (TN1641 sec. 5, tnr-max-counter = 16); they produced false weights on an empty tray.
WARMUP_FRAMES = 15

# A marker centre closer than this to the edge of the 54x42 view means the marker (25 mm,
# ~4 zones) is partly cut off and the tray may leave the view when it tilts: re-aim the sensor.
EDGE_MARGIN_ZONES = 5


@dataclass
class ToFResult:
    ok: bool = False                       # tray frame available
    n_markers: int = 0
    markers_uv: dict = field(default_factory=dict)   # corner name -> (u, v) zone coords
    quad_mm: float = 0.0                   # marker-centre quad side
    x_mm: Optional[float] = None
    y_mm: Optional[float] = None
    weight_uv: Optional[Tuple[float, float]] = None
    weight_height_mm: float = 0.0
    weight_dim_mm: float = 0.0
    candidates: List[tuple] = field(default_factory=list)  # (dim_mm, x_mm, y_mm, ok)
    height: Optional[np.ndarray] = None    # height above tray plane (mm), NaN = invalid
    excess: Optional[np.ndarray] = None    # height above empty-tray bg (mm), NaN = invalid
    tilt_deg: float = 0.0                  # tray normal vs sensor axis
    tray_xy: Optional[np.ndarray] = None   # (H, W, 2) tray-frame mm of every zone
    frame: Optional[tuple] = None          # (origin, ex, ey) in sensor coordinates
    proc_ms: float = 0.0
    edge_warn: str = ""                   # e.g. "bottom": a marker is near the edge of the view


class TrayToF:
    def __init__(self, h: int = 42, w: int = 54):
        v, u = np.mgrid[0:h, 0:w].astype(np.float32)
        self.rx, self.ry = (u - CX) / FOCAL_ZONES, (v - CY) / FOCAL_ZONES
        self.plane = None
        self.rng = np.random.default_rng(0)
        self.bg = load_background()

    # ── tray plane ────────────────────────────────────────────────────────
    @staticmethod
    def _fit(Q):
        c = Q.mean(0)
        n = np.linalg.svd(Q - c, full_matrices=False)[2][-1]
        n = -n if n[2] > 0 else n          # normal points toward the sensor
        return np.r_[n, -n @ c]

    def _plane(self, P, depth, valid):
        if self.plane is not None:
            sel = valid & (np.abs(P @ self.plane[:3] + self.plane[3]) < 8)
            if sel.sum() > 150:
                return self._fit(P[sel])
        h, w = depth.shape                 # (re)seed from the surface in the middle of the view
        mid = depth[h // 3:2 * h // 3, w // 3:2 * w // 3]
        mid = mid[(mid > 20) & (mid < 12000)]
        if mid.size == 0:
            return None
        Q = P[valid & (np.abs(depth - np.median(mid)) < 60)]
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
        return self._fit(Q[best]) if best is not None else None

    def _on_plane(self, uv):
        uv = np.atleast_2d(np.asarray(uv, np.float64))
        ray = np.c_[(uv[:, 0] - CX) / FOCAL_ZONES, (uv[:, 1] - CY) / FOCAL_ZONES, np.ones(len(uv))]
        t = -self.plane[3] / (ray @ self.plane[:3])
        return ray * t[:, None]

    # ── markers ───────────────────────────────────────────────────────────
    def _markers(self, refl, hgt, valid):
        """Bright zones lying flat on the plane; returns {corner: (u, v)}."""
        flat = valid & (np.abs(np.nan_to_num(hgt, nan=999)) < WEIGHT_HEIGHT_MM / 2)
        r = np.nan_to_num(refl).astype(np.float32)
        if flat.sum() < 50:
            return {}
        top = float(r[flat].max())
        t8, _ = cv2.threshold((np.clip(r[flat] / top, 0, 1) * 255).astype(np.uint8), 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)   # black tray vs white paper
        bright = ((r > t8 / 255 * top) & flat).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(bright)
        uv, area = [], []
        for i in range(1, n):
            if st[i, 4] < 3:
                continue
            m = lab == i
            ww = r[m]
            vv, uu = np.nonzero(m)
            uv.append(((uu * ww).sum() / ww.sum(), (vv * ww).sum() / ww.sum()))
            area.append(st[i, 4])
        if len(uv) < MIN_MARKERS:
            return {}
        uv = np.array(uv)
        P = self._on_plane(uv)

        def square_err(idx):
            q = P[list(idx)]
            c = q.mean(0)
            q = q[np.argsort(np.arctan2(*(q - c)[:, [1, 0]].T))]
            s = np.linalg.norm(q - np.roll(q, -1, 0), axis=1)
            d = [np.linalg.norm(q[0] - q[2]), np.linalg.norm(q[1] - q[3])]
            return (s.std() / s.mean() + abs(d[0] - d[1]) / np.mean(d)
                    + abs(np.mean(d) / s.mean() - math.sqrt(2)) / math.sqrt(2))

        chosen = None
        if len(uv) >= 4:
            errs = [(square_err(idx), idx) for idx in itertools.combinations(range(len(uv)), 4)]
            e, idx = min(errs)
            if e < 0.2:
                chosen = list(idx)
        if chosen is None:
            # one marker hidden (e.g. under the weight): best right-angle triple
            best = None
            for idx in itertools.combinations(range(len(uv)), 3):
                q = P[list(idx)]
                for k in range(3):        # k = right-angle corner
                    a, b = q[(k + 1) % 3] - q[k], q[(k + 2) % 3] - q[k]
                    la, lb = np.linalg.norm(a), np.linalg.norm(b)
                    err = abs(a @ b) / (la * lb) + abs(la - lb) / max(la, lb)
                    if best is None or err < best[0]:
                        best = (err, idx, k)
            if best is None or best[0] > 0.2:
                return {}
            _, idx, k = best
            pts = uv[list(idx)]
            missing = pts[(k + 1) % 3] + pts[(k + 2) % 3] - pts[k]
            quad = np.vstack([pts, missing])
            known = [True, True, True, False]
        else:
            quad = uv[chosen]
            known = [True] * 4

        # name the corners: clockwise in the image, starting from the image top-left
        c = quad.mean(0)
        order = np.argsort(np.arctan2(quad[:, 1] - c[1], quad[:, 0] - c[0]))
        quad, known = quad[order], [known[i] for i in order]
        start = int(np.argmin(quad[:, 0] - c[0] + quad[:, 1] - c[1]))   # most top-left in the image
        out = {}
        for k in range(4):
            j = (start + k) % 4
            out[ID_TO_CORNER[TOF_CLOCKWISE_IDS[k]]] = (tuple(quad[j]), known[j])
        return out

    # ── main ──────────────────────────────────────────────────────────────
    def update(self, depth: np.ndarray, refl: np.ndarray) -> ToFResult:
        t0 = time.perf_counter()
        r = ToFResult()
        valid = (depth > 20) & (depth < 12000)
        P = np.stack([self.rx * depth, self.ry * depth, depth], -1)
        self.plane = self._plane(P, depth, valid)
        if self.plane is None:
            r.proc_ms = (time.perf_counter() - t0) * 1e3
            return r
        n = self.plane[:3]
        hgt = np.where(valid, P @ n + self.plane[3], np.nan)
        r.height = hgt
        r.tilt_deg = float(np.degrees(np.arccos(min(1.0, abs(n[2])))))

        mk = self._markers(refl, hgt, valid)
        r.n_markers = sum(1 for _, k in mk.values() if k)
        if len(mk) < 4:
            r.proc_ms = (time.perf_counter() - t0) * 1e3
            return r
        r.markers_uv = {name: uv for name, (uv, _) in mk.items()}
        H_, W_ = depth.shape
        uvs = np.array([uv for uv, _ in mk.values()])
        m = EDGE_MARGIN_ZONES
        r.edge_warn = ",".join(side for side, bad in (
            ("left", uvs[:, 0].min() < m), ("top", uvs[:, 1].min() < m),
            ("right", uvs[:, 0].max() > W_ - 1 - m), ("bottom", uvs[:, 1].max() > H_ - 1 - m)) if bad)
        q = self._on_plane([mk[name][0] for name in tv.CORNER_ORDER])   # TL, TR, BR, BL
        origin = q.mean(0)
        ex = (q[1] - q[0]) + (q[2] - q[3])
        ex -= (ex @ n) * n
        ex /= np.linalg.norm(ex)
        ey = np.cross(n, ex)
        if ey @ ((q[3] - q[0]) + (q[2] - q[1])) < 0:
            ey = -ey
        r.quad_mm = float(np.mean(np.linalg.norm(q - np.roll(q, -1, 0), axis=1)))
        r.ok = True
        half = tv.valid_half_mm(r.quad_mm)

        # tray-frame position of every zone (dropped onto the tray along the normal)
        F = P - np.nan_to_num(hgt)[..., None] * n - origin
        r.tray_xy = np.stack([F @ ex, F @ ey], -1)
        r.frame = (origin, ex, ey)

        # weight: region standing up off the (empty-tray) background, sized like the weight
        excess = hgt - (bg_lookup(self.bg, r.tray_xy) if self.bg is not None else 0.0)
        r.excess = excess
        hn = np.nan_to_num(excess, nan=-999)
        tall = ((hn > WEIGHT_HEIGHT_MM / 2) & (np.nan_to_num(hgt, nan=999) < 2 * WEIGHT_HEIGHT_MM)).astype(np.uint8)
        nl, lab, st, _ = cv2.connectedComponentsWithStats(tall, connectivity=8)
        zone_mm = float(np.median(depth[valid])) / FOCAL_ZONES
        max_dim = WEIGHT_MAX_DIM_MM + 2 * zone_mm          # + one zone of blur on each side
        best = None
        rr = np.nan_to_num(refl).astype(np.float32)
        for i in range(1, nl):
            m = lab == i
            hm = hgt[m]
            dim = float(np.max(np.ptp(np.c_[(P[m] - origin) @ ex, (P[m] - origin) @ ey], 0)))
            # Centre: soft region (anything >5 mm up within 2 zones of the blob), weighted by
            # excess height x reflectance (the white-marked top reads brightest). Hard cut-offs
            # made single 6 mm zones flip in and out and the centre jump; on a recording with
            # the weight at rest this cut jumps >2.2 mm from 10 to 2 frames.
            soft = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & (hn > 5)
            w = np.clip(hn[soft], 0, None) * rr[soft]
            if w.sum() <= 0:
                w = np.ones(int(soft.sum()))
            x, y = (r.tray_xy[soft] * w[:, None]).sum(0) / w.sum()
            ok = (WEIGHT_MIN_DIM_MM <= dim <= max_dim          # blur only enlarges, never shrinks
                  and abs(x) <= half and abs(y) <= half)
            r.candidates.append((dim, float(x), float(y), ok))
            if ok and (best is None or float(np.nanmax(hm)) > best[0]):
                vv, uu = np.nonzero(m)
                best = (float(np.nanmax(hm)), float(x), float(y), dim, (float(uu.mean()), float(vv.mean())))
        if best is not None:
            r.weight_height_mm, r.x_mm, r.y_mm, r.weight_dim_mm, r.weight_uv = best
        r.proc_ms = (time.perf_counter() - t0) * 1e3
        return r


# ── empty-tray background (claw etc.) in tray coordinates ───────────────────

def _bg_index(bg, xy):
    i = np.floor((xy[..., 0] + bg["half"]) / BG_CELL_MM).astype(int)
    j = np.floor((xy[..., 1] + bg["half"]) / BG_CELL_MM).astype(int)
    n = bg["height"].shape[0]
    inside = (i >= 0) & (i < n) & (j >= 0) & (j < n)
    return np.clip(i, 0, n - 1), np.clip(j, 0, n - 1), inside


def bg_lookup(bg, tray_xy):
    """Empty-tray height (mm) under each zone; 0 where the background was never seen."""
    i, j, inside = _bg_index(bg, np.nan_to_num(tray_xy, nan=1e9))
    return np.where(inside, bg["height"][j, i], 0.0)


def build_background(results):
    """Per-cell max height over empty-tray frames, grown by one zone to absorb edge blur."""
    half = tv.valid_half_mm(np.median([r.quad_mm for r in results])) + 40.0
    n = int(np.ceil(2 * half / BG_CELL_MM))
    grid = np.full((n, n), np.nan, np.float32)
    bg = {"half": half, "height": grid}
    for r in results:
        hv = np.isfinite(r.height)
        i, j, inside = _bg_index(bg, r.tray_xy[hv])
        h = r.height[hv]
        for ii, jj, hh in zip(i[inside], j[inside], h[inside]):
            if not hh <= grid[jj, ii]:          # also true when the cell is still NaN
                grid[jj, ii] = hh
    grid = np.nan_to_num(grid, nan=0.0)
    k = max(3, int(round(2 * 6.0 / BG_CELL_MM)) | 1)   # ~one 6 mm zone of blur on each side
    bg["height"] = cv2.dilate(np.clip(grid, 0, None), np.ones((k, k), np.uint8))
    return bg


def load_background(path=BG_PATH):
    try:
        z = np.load(path)
        return {"half": float(z["half"]), "height": z["height"]}
    except (FileNotFoundError, OSError):
        return None


# ── rectified top-down views (tray_vision.py RECT_PX frame, for VLM) ─────────

VLM_HEIGHT_MIN_MM = 5.0
VLM_HEIGHT_MAX_MM = 80.0
VLM_HEIGHT_CUTOFF_MM = 250.0


def _marker_homography_px(r: ToFResult) -> Optional[np.ndarray]:
    """Homography from ToF (u, v) zones to tray_vision rectified pixels (RECT_PX)."""
    if not r.ok or len(r.markers_uv) < 4 or r.quad_mm <= 0:
        return None
    src = np.array([r.markers_uv[c] for c in tv.CORNER_ORDER], np.float32)
    c = tv.RECT_PX / 2.0
    half_px = (r.quad_mm / 2.0) * tv.PX_PER_MM
    dst = np.array([
        [c - half_px, c - half_px],
        [c + half_px, c - half_px],
        [c + half_px, c + half_px],
        [c - half_px, c + half_px],
    ], np.float32)
    return cv2.getPerspectiveTransform(src, dst)


def rectify_reflectance(refl: Optional[np.ndarray], r: ToFResult) -> Optional[np.ndarray]:
    """Warp ToF IR reflectance into a top-down (RECT_PX, RECT_PX, 3) tray image."""
    if refl is None:
        return None
    H = _marker_homography_px(r)
    if H is None:
        return None
    rr = np.nan_to_num(refl, nan=0.0).astype(np.float32)
    hi = max(float(np.percentile(rr, 99)), 1e-3)
    gray8 = (np.clip(rr / hi, 0.0, 1.0) * 255.0).astype(np.uint8)
    rect_gray = cv2.warpPerspective(
        gray8, H, (tv.RECT_PX, tv.RECT_PX),
        flags=cv2.INTER_LINEAR, borderValue=0,
    )
    return cv2.cvtColor(rect_gray, cv2.COLOR_GRAY2BGR)


def _estimate_zone_mm(r: ToFResult) -> float:
    """Estimate physical spacing (mm) between adjacent ToF zones on the tray."""
    if r.tray_xy is None or r.height is None:
        return 6.0
    flat = np.isfinite(r.height) & (np.abs(r.height) < WEIGHT_HEIGHT_MM / 2)
    pair = flat[:, :-1] & flat[:, 1:]
    if int(pair.sum()) < 20:
        return 6.0
    dx = np.linalg.norm(r.tray_xy[:, 1:, :] - r.tray_xy[:, :-1, :], axis=-1)
    med = float(np.median(dx[pair]))
    return float(np.clip(med, 3.0, 12.0))


def rectify_height(refl: Optional[np.ndarray], r: ToFResult, use_excess: bool = True) -> Optional[np.ndarray]:
    """Render a parallax-free top-down (RECT_PX, RECT_PX, 3) height-above-tray map.

    Uses r.tray_xy (orthogonal 3D projection onto the tray plane) so tall objects
    such as the weight, obstacles, or a pointing finger land at their true
    (x_mm, y_mm) coordinates, overlaid on a muted IR reflectance base for tray
    and corner-marker context.
    """
    if not r.ok or r.tray_xy is None:
        return None
    h_fg = r.excess if (use_excess and r.excess is not None) else r.height
    h_val = r.height if r.height is not None else h_fg
    if h_fg is None or h_val is None:
        return None

    refl_bgr = rectify_reflectance(refl, r) if refl is not None else None
    if refl_bgr is not None:
        base = (refl_bgr.astype(np.float32) * 0.55).astype(np.uint8)
    else:
        base = np.full((tv.RECT_PX, tv.RECT_PX, 3), 24, dtype=np.uint8)

    half_view = tv.VIEW_MM / 2.0 + 15.0
    x_mm = r.tray_xy[..., 0]
    y_mm = r.tray_xy[..., 1]
    sel = (
        np.isfinite(h_fg) & np.isfinite(h_val) & np.isfinite(x_mm) & np.isfinite(y_mm)
        & (h_fg >= VLM_HEIGHT_MIN_MM) & (h_val >= VLM_HEIGHT_MIN_MM)
        & (h_val <= VLM_HEIGHT_CUTOFF_MM)
        & (np.abs(x_mm) <= half_view) & (np.abs(y_mm) <= half_view)
    )
    if not np.any(sel):
        return base

    xs, ys, hs = x_mm[sel], y_mm[sel], h_val[sel]
    zone_mm = _estimate_zone_mm(r)
    rad_px = max(6, int(round(0.65 * zone_mm * tv.PX_PER_MM)))
    c = tv.RECT_PX / 2.0

    # Paint ascending by height so taller zones (object top, pointing finger) stay on top.
    h_canvas = np.zeros((tv.RECT_PX, tv.RECT_PX), dtype=np.float32)
    for idx in np.argsort(hs):
        px = int(round(c + float(xs[idx]) * tv.PX_PER_MM))
        py = int(round(c + float(ys[idx]) * tv.PX_PER_MM))
        cv2.circle(h_canvas, (px, py), rad_px, float(hs[idx]), -1)

    h_smooth = cv2.GaussianBlur(h_canvas, (9, 9), 0)
    mask = h_smooth >= VLM_HEIGHT_MIN_MM
    if not np.any(mask):
        return base

    # Map [VLM_HEIGHT_MIN_MM, VLM_HEIGHT_MAX_MM] into [0.16, 1.0] of INFERNO
    # so even low 5-10 mm objects stand out clearly against the dark base.
    norm = np.clip((h_smooth - VLM_HEIGHT_MIN_MM) / (VLM_HEIGHT_MAX_MM - VLM_HEIGHT_MIN_MM), 0.0, 1.0)
    idx8 = np.clip((0.16 + 0.84 * norm) * 255.0, 0, 255).astype(np.uint8)
    heat = cv2.applyColorMap(idx8, cv2.COLORMAP_INFERNO)

    out = base.copy()
    alpha = np.clip((h_smooth - VLM_HEIGHT_MIN_MM) / 5.0, 0.35, 0.90)
    m3 = mask[..., None]
    a3 = alpha[..., None]
    blended = (a3 * heat.astype(np.float32) + (1.0 - a3) * base.astype(np.float32)).astype(np.uint8)
    out = np.where(m3, blended, out)
    return out


def height_colorbar(width: int, height: int = 34) -> np.ndarray:
    """Compact horizontal INFERNO legend bar matching rectify_height()."""
    bar = np.zeros((height, width, 3), dtype=np.uint8)
    x0, x1 = 100, width - 16
    ramp_w = max(1, x1 - x0)
    grad = np.linspace(0.16, 1.0, ramp_w, dtype=np.float32)
    idx8 = np.tile((grad * 255.0).astype(np.uint8), (12, 1))
    strip = cv2.applyColorMap(idx8, cv2.COLORMAP_INFERNO)
    bar[4:16, x0:x1] = strip
    cv2.rectangle(bar, (x0, 4), (x1, 16), (120, 120, 120), 1)
    cv2.putText(bar, "Height (mm):", (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1)
    for val, lbl in ((5.0, "5"), (20.0, "20"), (35.0, "35 (wt)"), (55.0, "55"), (80.0, "80+ (hand)")):
        frac = (val - VLM_HEIGHT_MIN_MM) / (VLM_HEIGHT_MAX_MM - VLM_HEIGHT_MIN_MM)
        tx = int(round(x0 + frac * ramp_w))
        cv2.line(bar, (tx, 16), (tx, 19), (200, 200, 200), 1)
        off = -64 if val >= 80.0 else (-20 if val == 35.0 else -8)
        cv2.putText(bar, lbl, (max(x0 - 4, min(width - 78, tx + off)), 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (220, 220, 220), 1)
    return bar


def rectify_vlm_views(refl: Optional[np.ndarray], r: ToFResult):
    """Return (height_rect, refl_rect) top-down views in RECT_PX tray coordinates."""
    if not r.ok:
        return None, None
    return rectify_height(refl, r, use_excess=True), rectify_reflectance(refl, r)


# ── drop-in for tray_vision.VisionThread ─────────────────────────────────────

class ToFVisionThread(threading.Thread):
    """Continuous ToF tray detection with the same read API as tray_vision.VisionThread."""

    STALE_S = 0.5

    DEBUG_DIR = "/tmp/tof_dropouts"
    MAX_DEBUG_FRAMES = 8

    def __init__(self, fps: int = 30, debug_dropouts: bool = False):
        super().__init__(daemon=True, name="tray-tof")
        self.debug_dropouts = debug_dropouts
        self._debug_saved = 0
        self._lost_since = None
        from vl53l9_tof import USECASE_AR_PRECISION, VL53L9Sensor
        self.sensor = VL53L9Sensor(usecase=USECASE_AR_PRECISION, fps=fps, use_csi=True)
        self.tracker = TrayToF(self.sensor.height, self.sensor.width)
        self.lock = threading.Lock()
        self.xy, self.stamp = None, 0.0
        self.n_markers, self.marker_stamp = 0, 0.0
        self.last = ToFResult()
        self.last_ok_result = None
        self.last_ok_refl = None
        self.running = True
        self._bg_frames = None            # list while an empty-tray background is being recorded
        self._rec = None                  # list of (t, depth, refl) while recording raw frames

    def run(self):
        for _ in range(WARMUP_FRAMES):
            self.sensor.grab(timeout_ms=1500)
        while self.running:
            try:
                f = self.sensor.grab(timeout_ms=1000)
            except TimeoutError:
                continue
            r = self.tracker.update(f.depth_mm, f.reflectance)
            now = time.monotonic()
            self._maybe_save_dropout(f, r, now)
            if self._rec is not None:
                self._rec.append((now, f.depth_mm.copy(), f.reflectance.copy()))
            with self.lock:
                if self._bg_frames is not None and r.ok and r.n_markers == 4:
                    self._bg_frames.append(r)
                self.last = r
                if r.ok:
                    self.last_ok_result = r
                    self.last_ok_refl = f.reflectance.copy()
                self.n_markers, self.marker_stamp = r.n_markers, now
                if r.x_mm is not None:
                    self.xy, self.stamp = (r.x_mm, r.y_mm), now

    def _maybe_save_dropout(self, f, r, now):
        """Save the raw frame when the weight has been missing for 0.5 s (max MAX_DEBUG_FRAMES)."""
        if not self.debug_dropouts or self._debug_saved >= self.MAX_DEBUG_FRAMES or self._bg_frames is not None:
            return
        if r.x_mm is not None or self.xy is None:      # only after the weight has been seen once
            self._lost_since = None
            return
        if self._lost_since is None:
            self._lost_since = now
            return
        if now - self._lost_since < 0.5:
            return
        import os
        os.makedirs(self.DEBUG_DIR, exist_ok=True)
        self._debug_saved += 1
        self._lost_since = None
        path = f"{self.DEBUG_DIR}/drop{self._debug_saved:02d}.npz"
        np.savez(path, depth=f.depth_mm, refl=f.reflectance, last_xy=np.array(self.xy),
                 candidates=np.array(r.candidates, dtype=float).reshape(-1, 4))
        print(f"    [debug] saved {path} ({self.status()})")

    def start_recording(self):
        """Keep every raw frame until stop_recording() (for offline analysis)."""
        self._rec = []

    def stop_recording(self):
        rec, self._rec = self._rec or [], None
        return rec

    def start_background_capture(self):
        """Start recording the EMPTY tray, in the pose the controller will hold it."""
        with self.lock:
            self._bg_frames = []

    def finish_background_capture(self, path=BG_PATH):
        """Build, apply and save the background; returns the number of frames used."""
        with self.lock:
            frames, self._bg_frames = self._bg_frames or [], None
        if len(frames) < 30:
            return len(frames)
        bg = build_background(frames)
        self.tracker.bg = bg
        np.savez(path, half=bg["half"], height=bg["height"])
        return len(frames)

    def read(self):
        xy, _ = self.read_stamped()
        return xy

    def read_stamped(self):
        with self.lock:
            if self.xy is None or time.monotonic() - self.stamp > self.STALE_S:
                return None, 0.0
            return self.xy, self.stamp

    def read_vlm_views(self):
        """Latest top-down (height_rect, refl_rect) BGR images for VLM grounding."""
        with self.lock:
            r, refl = self.last_ok_result, self.last_ok_refl
        if r is None:
            return None, None
        return rectify_vlm_views(refl, r)

    def read_rect(self):
        """Latest rectified top-down height+reflectance ToF view (BGR) or None."""
        height_rect, _ = self.read_vlm_views()
        return height_rect

    def markers_ok(self):
        with self.lock:
            return self.n_markers >= MIN_MARKERS and time.monotonic() - self.marker_stamp < self.STALE_S

    def status(self):
        with self.lock:
            r = self.last
        if not r.ok:
            return f"markers {r.n_markers}/4 visible (need {MIN_MARKERS})"
        if r.x_mm is None:
            c = ", ".join(f"{d:.0f}mm@({x:+.0f},{y:+.0f}){'' if ok else ' REJECTED'}"
                          for d, x, y, ok in r.candidates[:4]) or "nothing above the tray"
            return f"markers {r.n_markers}/4, weight not found: {c}"
        warn = f" (tray near {r.edge_warn} edge of view)" if r.edge_warn else ""
        return (f"markers {r.n_markers}/4, weight {r.weight_height_mm:.0f}mm tall "
                f"@({r.x_mm:+.0f},{r.y_mm:+.0f}){warn}")

    def stop(self):
        self.running = False
        self.join(timeout=2.0)
        self.sensor.close()


# ── live view ────────────────────────────────────────────────────────────────

def render(refl, r: ToFResult, scale: int = 12) -> np.ndarray:
    up = lambda im: cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    px = lambda u, v: (int(u * scale + scale / 2), int(v * scale + scale / 2))
    rr = np.nan_to_num(refl)
    g = up(cv2.cvtColor((np.clip(rr / max(np.percentile(rr, 99), 1e-3), 0, 1) * 255).astype(np.uint8),
                        cv2.COLOR_GRAY2BGR))
    hh = np.nan_to_num(r.height, nan=-999) if r.height is not None else np.full(refl.shape, -999.0)
    hm = cv2.applyColorMap((np.clip((hh + 5) / 45, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    hm[(hh < -30) | (hh > 150)] = (60, 60, 60)
    hm = up(hm)
    for im in (g, hm):
        if r.markers_uv:
            pts = [px(*r.markers_uv[c]) for c in tv.CORNER_ORDER]
            cv2.polylines(im, [np.array(pts, np.int32)], True, (0, 255, 0), 2)
            for c, p in zip(tv.CORNER_ORDER, pts):
                cv2.putText(im, f"{c} id{tv.CORNER_IDS[c]}", (p[0] + 6, p[1] - 6), 0, 0.5, (0, 255, 0), 2)
        if r.weight_uv is not None:
            cv2.circle(im, px(*r.weight_uv), 14, (0, 0, 255), 3)
    # top-down tray frame
    S = g.shape[0]
    top = np.full((S, S, 3), 30, np.uint8)
    half = tv.valid_half_mm(r.quad_mm or None)
    k = (S - 40) / (2 * half)
    mm = lambda x, y: (int(S / 2 + x * k), int(S / 2 + y * k))
    q = (r.quad_mm or 100) / 2
    cv2.rectangle(top, mm(-tv.TRAY_MM / 2, -tv.TRAY_MM / 2), mm(tv.TRAY_MM / 2, tv.TRAY_MM / 2), (120, 120, 120), 1)
    for c, (sx, sy) in zip(tv.CORNER_ORDER, ((-1, -1), (1, -1), (1, 1), (-1, 1))):
        cv2.circle(top, mm(sx * q, sy * q), 6, (0, 255, 0), 2)
        cv2.putText(top, c, (mm(sx * q, sy * q)[0] - 10, mm(sx * q, sy * q)[1] - 10), 0, 0.45, (0, 255, 0), 1)
    if r.x_mm is not None:
        cv2.circle(top, mm(r.x_mm, r.y_mm), 10, (0, 0, 255), -1)
        cv2.putText(top, f"x={r.x_mm:+.0f} y={r.y_mm:+.0f} mm", (10, S - 12), 0, 0.6, (0, 0, 255), 2)
    for im, t in ((g, "reflectance"), (hm, "height above tray -5..+40 mm"), (top, "tray frame (tray_vision axes)")):
        cv2.putText(im, t, (8, 20), 0, 0.55, (0, 255, 255), 2)
    if r.edge_warn:
        cv2.putText(g, f"TRAY NEAR {r.edge_warn.upper()} EDGE - RE-AIM SENSOR", (8, g.shape[0] - 12), 0, 0.6, (0, 0, 255), 2)
    out = np.hstack([g, hm, top])
    bar = np.zeros((28, out.shape[1], 3), np.uint8)
    w = (f"weight {r.weight_height_mm:.0f}mm tall @ ({r.x_mm:+.0f},{r.y_mm:+.0f}) mm" if r.x_mm is not None
         else "weight --")
    cv2.putText(bar, f"markers {r.n_markers}/4  quad {r.quad_mm:.0f}mm  tilt {r.tilt_deg:.1f}deg  {w}  "
                     f"{r.proc_ms:.1f}ms", (6, 19), 0, 0.55, (255, 255, 255), 1)
    return np.vstack([bar, out])


def main():
    from vl53l9_tof import USECASE_AR_PRECISION, VL53L9Sensor

    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after N seconds (0 = until q)")
    ap.add_argument("--log", default="", help="CSV log path")
    ap.add_argument("--calibrate", action="store_true",
                    help=f"record the EMPTY tray (weight removed) into {BG_PATH}")
    args = ap.parse_args()

    if args.calibrate:
        trk = TrayToF()
        trk.bg = None
        res = []
        with VL53L9Sensor(usecase=USECASE_AR_PRECISION, fps=30, use_csi=True) as tof:
            for _ in range(WARMUP_FRAMES):
                tof.grab(timeout_ms=1500)
            while len(res) < 90:
                f = tof.grab(timeout_ms=1500)
                r = trk.update(f.depth_mm, f.reflectance)
                if r.ok and r.n_markers == 4:
                    res.append(r)
        bg = build_background(res)
        np.savez(BG_PATH, half=bg["half"], height=bg["height"])
        print(f"saved {BG_PATH}: {len(res)} frames, max background height "
              f"{bg['height'].max():.0f} mm (the claw)")
        return

    trk = TrayToF()
    log_f = open(args.log, "w", newline="") if args.log else None
    log = csv.writer(log_f) if log_f else None
    if log:
        log.writerow(["t_s", "frame", "ok", "n_markers", "quad_mm", "tilt_deg", "x_mm", "y_mm",
                      "weight_h_mm", "weight_dim_mm", "proc_ms"])
    n = n_ok = n_w = 0
    with VL53L9Sensor(usecase=USECASE_AR_PRECISION, fps=30, use_csi=True) as tof:
        for _ in range(WARMUP_FRAMES):
            tof.grab(timeout_ms=1500)
        t0 = t_print = time.monotonic()
        while True:
            f = tof.grab(timeout_ms=1500)
            r = trk.update(f.depth_mm, f.reflectance)
            now = time.monotonic()
            n, n_ok, n_w = n + 1, n_ok + r.ok, n_w + (r.x_mm is not None)
            if log:
                log.writerow([f"{now - t0:.3f}", f.frame_counter, int(r.ok), r.n_markers, f"{r.quad_mm:.1f}",
                              f"{r.tilt_deg:.2f}", "" if r.x_mm is None else f"{r.x_mm:.1f}",
                              "" if r.y_mm is None else f"{r.y_mm:.1f}", f"{r.weight_height_mm:.1f}",
                              f"{r.weight_dim_mm:.1f}", f"{r.proc_ms:.2f}"])
            if now - t_print >= 1.0:
                w = f"weight ({r.x_mm:+6.1f},{r.y_mm:+6.1f}) mm" if r.x_mm is not None else "weight --"
                if r.edge_warn:
                    w += f"  !! tray near {r.edge_warn} edge of view - re-aim the sensor"
                print(f"[{now - t0:5.1f}s] {n / (now - t0):4.1f} FPS  markers {r.n_markers}/4  "
                      f"quad {r.quad_mm:.0f}mm  tilt {r.tilt_deg:4.1f}  {w}  {r.proc_ms:.1f}ms", flush=True)
                t_print = now
            if not args.headless:
                cv2.imshow("VL53L9 tray (ToF)", render(f.reflectance, r))
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    break
                if k == ord("s"):
                    p = time.strftime("tray_tof_%Y%m%d_%H%M%S.png")
                    cv2.imwrite(p, render(f.reflectance, r))
                    print("saved", p)
            if args.seconds and now - t0 >= args.seconds:
                break
    if log_f:
        log_f.close()
    dt = time.monotonic() - t0
    print(f"done: {n} frames in {dt:.1f}s ({n / dt:.1f} FPS), tray found {n_ok / max(n, 1):.0%}, "
          f"weight found {n_w / max(n, 1):.0%}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
