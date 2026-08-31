"""DICOM series / single DICOM -> one informative RGB slice.

Slice choice is lung-area when lung is present, HU-histogram entropy
otherwise. Max-tissue is deliberately NOT the default: on a chest CT the
most solid cross-section is the shoulders or the liver, not mid-lung.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from . import common
from .common import warn

DICOM_SLICE_STRATEGY = "auto"       # auto | lung | entropy | body | middle
DICOM_WINDOW_MODE    = "header"     # header | fixed | rgb3 | percentile
DICOM_FIXED_WINDOW   = (40.0, 400.0)        # (centre, width) HU, for "fixed"
DICOM_FRAMING        = "body_crop"  # body_crop | full | crop_pad
DICOM_CROP_MARGIN    = 0.03         # fraction of the frame added around the body
DICOM_BODY_HU        = -500.0       # air/table vs patient
DICOM_EXTENT_FRAC    = 0.20         # crop rows/cols holding >=20% of peak body width
DICOM_LUNG_BAND      = (-950.0, -500.0)
LOADER_VERBOSE       = False        # True also logs clean loads; off by default

DICOM_CT_WINDOWS = {"lung": (-600.0, 1500.0),
              "soft": (40.0, 400.0),
              "bone": (400.0, 1800.0)}

try:
    import pydicom
    HAVE_PYDICOM = True
except Exception:                                    # noqa: BLE001
    HAVE_PYDICOM = False


def is_dicom(p):
    try:
        with open(p, "rb") as f:
            return f.read(132)[128:132] == b"DICM"
    except Exception:                                # noqa: BLE001
        return False


def _num(v, default=0.0):
    """DICOM numerics arrive as MultiValue, DSfloat, or '-0450\\-0450' strings."""
    if v is None:
        return float(default)
    if isinstance(v, (list, tuple)) or type(v).__name__ == "MultiValue":
        return _num(v[0], default) if len(v) else float(default)
    try:
        return float(v)
    except (TypeError, ValueError):
        try:
            return float(str(v).split("\\")[0])
        except (TypeError, ValueError):
            return float(default)


# ---------------------------------------------------------------- reading
def _read_dicom_volume(path):
    """-> (vol[z,y,x] float32 in HU, ds0, issues). Sorted by position along the
    slice normal; filenames are UUIDs in LIDC-style exports and carry no order."""
    from collections import Counter
    from pathlib import Path as _P

    p = _P(path)
    files = ([f for f in p.iterdir()
              if f.is_file() and not f.name.startswith(".") and is_dicom(f)]
             if p.is_dir() else [p])
    if not files:
        raise FileNotFoundError(f"no DICOM files in {p}")

    issues = []
    heads, unreadable = [], 0
    for f in files:
        try:
            heads.append((f, pydicom.dcmread(str(f), stop_before_pixels=True, force=True)))
        except Exception:                            # noqa: BLE001
            unreadable += 1
    if unreadable:
        issues.append(f"{unreadable}/{len(files)} headers unreadable")
    if not heads:
        raise RuntimeError(f"no readable DICOM headers in {p}")

    uids = Counter(getattr(d, "SeriesInstanceUID", "?") for _, d in heads)
    if len(uids) > 1:                                # several series share the folder
        keep = uids.most_common(1)[0][0]
        issues.append(f"{len(uids)} series in folder, kept largest ({uids[keep]} slices)")
        heads = [(f, d) for f, d in heads if getattr(d, "SeriesInstanceUID", "?") == keep]

    iop = [float(x) for x in getattr(heads[0][1],
                                     "ImageOrientationPatient", [1, 0, 0, 0, 1, 0])]
    normal = np.cross(iop[:3], iop[3:])

    def _pos(d):
        ipp = getattr(d, "ImagePositionPatient", None)
        return None if ipp is None else float(np.dot([float(x) for x in ipp], normal))

    if all(_pos(d) is not None for _, d in heads):
        heads.sort(key=lambda h: _pos(h[1]))
        locs = np.array([_pos(d) for _, d in heads])
        if locs.size > 2:
            gaps = np.diff(locs)
            if float(np.ptp(gaps)) > 1e-3:      # ndarray.ptp() removed in NumPy 2.0
                issues.append(f"non-uniform slice spacing "
                              f"[{gaps.min():.3f}, {gaps.max():.3f}] mm")
    else:                                            # last resort
        issues.append("no ImagePositionPatient; ordered by InstanceNumber")
        heads.sort(key=lambda h: int(getattr(h[1], "InstanceNumber", 0) or 0))

    ds0 = heads[0][1]
    slope = _num(getattr(ds0, "RescaleSlope", 1), 1.0)
    inter = _num(getattr(ds0, "RescaleIntercept", 0), 0.0)
    mono1 = getattr(ds0, "PhotometricInterpretation", "") == "MONOCHROME1"

    planes, bad = [], 0
    for f, _ in heads:
        try:
            a = pydicom.dcmread(str(f), force=True).pixel_array.astype(np.float32)
        except Exception:                            # noqa: BLE001
            bad += 1
            continue
        if a.ndim == 3 and a.shape[-1] == 3:         # RGB capture (US/secondary)
            a = a.mean(-1)
        elif a.ndim == 3:                            # multi-frame in one file
            planes.extend(list(a.astype(np.float32) * slope + inter))
            continue
        planes.append(a * slope + inter)

    if bad:
        issues.append(f"{bad} slice(s) failed to decode and were dropped")
    if not planes:
        raise RuntimeError(f"no decodable pixel data in {p}")
    shapes = {a.shape for a in planes}
    if len(shapes) > 1:                              # ragged series cannot be stacked
        ref = max(shapes, key=lambda s_: s_[0] * s_[1])
        issues.append(f"slice shapes differ {sorted(shapes)}; kept {ref} only")
        planes = [a for a in planes if a.shape == ref]
    vol = np.stack(planes).astype(np.float32)
    if mono1:
        vol = vol.max() - vol
    return vol, ds0, issues


# ---------------------------------------------------------------- slice pick
def _entropy(sl):
    m = sl > DICOM_BODY_HU
    if m.sum() < 100:
        return 0.0
    h, _ = np.histogram(sl[m], bins=64, range=(-1000.0, 1000.0))
    tot = h.sum()
    if tot == 0:
        return 0.0
    p = h.astype(np.float64) / tot
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def pick_slice(vol, strategy=None):
    """-> (z, diagnostics). Pure and deterministic."""
    strategy = strategy or DICOM_SLICE_STRATEGY
    n = vol.shape[0]
    if n == 1:
        return 0, {"strategy_used": "single", "scores": np.zeros(1), "occupied": (0, 0)}

    sub = np.clip(vol[:, ::4, ::4], -1000.0, 1000.0)   # metal streaks skew entropy
    body = (sub > DICOM_BODY_HU).mean(axis=(1, 2))
    occ = np.flatnonzero(body > 0.02)                  # drop empty end slices
    if occ.size == 0:
        occ = np.arange(n)
    lo, hi = int(occ[0]), int(occ[-1])

    lung = ((sub > DICOM_LUNG_BAND[0]) & (sub < DICOM_LUNG_BAND[1])).mean(axis=(1, 2))

    if strategy == "auto":
        strategy = "lung" if lung[lo:hi + 1].max() > 0.05 else "entropy"

    if strategy == "lung":
        scores = lung
    elif strategy == "body":
        scores = body
    elif strategy == "middle":
        scores = -np.abs(np.arange(n) - (lo + hi) / 2.0)
    else:
        strategy = "entropy"
        scores = np.array([_entropy(sub[z]) for z in range(n)])

    masked = np.full(n, -np.inf)
    masked[lo:hi + 1] = scores[lo:hi + 1]
    peak = float(np.max(masked))
    # score curves are flat near the peak; break ties toward the centre so the
    # pick is stable across near-identical volumes
    near = np.flatnonzero(masked >= peak - 0.01 * abs(peak) if peak > 0 else masked >= peak)
    centre = (lo + hi) / 2.0
    z = int(near[np.argmin(np.abs(near - centre))])
    return z, {"strategy_used": strategy, "scores": scores,
               "body": body, "lung": lung, "occupied": (lo, hi)}


# ---------------------------------------------------------------- rendering
def _window(sl, centre, width):
    width = max(float(width), 1.0)
    lo = float(centre) - width / 2.0
    return np.clip((sl - lo) / width, 0.0, 1.0)


def _to_rgb(sl, ds0, vol, mode=None):
    mode = mode or DICOM_WINDOW_MODE
    if mode == "rgb3":
        chans = [_window(sl, *DICOM_CT_WINDOWS[k]) for k in ("lung", "soft", "bone")]
        return (np.stack(chans, -1) * 255.0).astype(np.uint8)
    if mode == "percentile":
        p_lo, p_hi = np.percentile(vol, [0.5, 99.5])
        g = np.clip((sl - p_lo) / max(p_hi - p_lo, 1e-6), 0.0, 1.0)
    elif mode == "fixed":
        g = _window(sl, *DICOM_FIXED_WINDOW)
    else:                                            # "header"
        c = getattr(ds0, "WindowCenter", None)
        w = getattr(ds0, "WindowWidth", None)
        if c is None or w is None or _num(w, 0) <= 0:
            c, w = DICOM_FIXED_WINDOW
        g = _window(sl, _num(c), _num(w))
    return (np.stack([g, g, g], -1) * 255.0).astype(np.uint8)


def _frame(rgb, sl, mode=None):
    mode = mode or DICOM_FRAMING
    if mode == "full":
        return rgb
    m = sl > DICOM_BODY_HU
    if not m.any():
        return rgb
    # Density-filtered extent: the scanner table is a thin high-HU arc that
    # `any()` would include. Keep only rows/cols carrying real body width.
    rc, cc = m.sum(1), m.sum(0)
    rows = np.flatnonzero(rc >= DICOM_EXTENT_FRAC * rc.max())
    cols = np.flatnonzero(cc >= DICOM_EXTENT_FRAC * cc.max())
    if rows.size == 0 or cols.size == 0:
        rows, cols = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    my = int(DICOM_CROP_MARGIN * sl.shape[0])
    mx = int(DICOM_CROP_MARGIN * sl.shape[1])
    r0, r1 = max(0, rows[0] - my), min(sl.shape[0], rows[-1] + 1 + my)
    c0, c1 = max(0, cols[0] - mx), min(sl.shape[1], cols[-1] + 1 + mx)
    out = rgb[r0:r1, c0:c1]
    if mode == "crop_pad":
        h, w = out.shape[:2]
        s = max(h, w)
        pad = np.zeros((s, s, 3), np.uint8)
        pad[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = out
        out = pad
    return out


def load_volume_image(path):
    """DICOM folder or file -> (PIL RGB, issues). Caller emits the warning."""
    vol, ds0, issues = _read_dicom_volume(path)
    z, diag = pick_slice(vol)
    sl = vol[z]

    if DICOM_WINDOW_MODE == "header":
        c, w = getattr(ds0, "WindowCenter", None), getattr(ds0, "WindowWidth", None)
        if c is None or w is None or _num(w, 0) <= 0:
            issues.append(f"no usable WindowCenter/Width in header; "
                          f"fell back to {DICOM_FIXED_WINDOW}")

    img = Image.fromarray(_frame(_to_rgb(sl, ds0, vol), sl))
    if common.LOADER_VERBOSE:
        print(f"[LOAD] {path}: {vol.shape} -> slice {z} ({diag['strategy_used']}) "
              f"-> {img.size} [{DICOM_WINDOW_MODE}/{DICOM_FRAMING}]", flush=True)
    return img, issues
