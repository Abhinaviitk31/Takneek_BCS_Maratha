"""Multi-channel fluorescence folders (Human Protein Atlas layout).

A folder of <id>_red / _green / _blue / _yellow greyscale images is ONE
sample: four filter exposures of one field of view, pixel-registered.

    G = green   (the antibody-stained protein of interest)
    B = blue    (nucleus, DAPI)
    R = red and yellow combined  (microtubules + endoplasmic reticulum)

Missing channels, unreadable files, corrupt images, size mismatches and
duplicates are all collected as issues and worked around; nothing raises.
"""
from __future__ import annotations

import re as _re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from . import common


HPA_R_COMBINE      = "max"          # max | sum | mean | weighted
HPA_YELLOW_WEIGHT  = 0.5            # only for HPA_R_COMBINE == "weighted"
HPA_NORMALIZE      = "percentile"   # percentile | none
HPA_PERCENTILES    = (0.5, 99.8)
HPA_CHANNELS       = ("red", "green", "blue", "yellow")

_CHAN_RE = _re.compile(r"[_\-]?(red|green|blue|yellow)$", _re.IGNORECASE)
_IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def _channel_files(folder):
    """-> ({channel: Path}, [issues]) for the best channel group in `folder`."""
    from collections import defaultdict
    from pathlib import Path as _P

    issues = []
    p = _P(folder)
    if not p.is_dir():
        return {}, issues
    try:
        entries = sorted(p.iterdir())
    except OSError as e:
        issues.append(f"cannot list directory: {type(e).__name__}: {e}")
        return {}, issues

    groups, dupes = defaultdict(dict), []
    for f in entries:
        if not f.is_file() or f.name.startswith("."):
            continue
        if f.suffix.lower() not in _IMG_EXTS:
            continue
        m = _CHAN_RE.search(f.stem)
        if not m:
            continue
        prefix, chan = f.stem[:m.start()], m.group(1).lower()
        if chan in groups[prefix]:
            dupes.append(f"{groups[prefix][chan].name} / {f.name}")
        groups[prefix][chan] = f

    if dupes:
        issues.append(f"duplicate channel files, keeping the last: {dupes}")
    if not groups:
        return {}, issues

    best = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))[0]
    if len(groups) > 1:
        issues.append(f"{len(groups)} channel groups present "
                      f"{sorted(groups)}; using {best[0] or '<no prefix>'!r}")
    return best[1], issues


def is_channel_folder(folder):
    """At least two named filters present -> treat as one multi-channel sample."""
    return len(_channel_files(folder)[0]) >= 2


def _probe(path):
    """-> ((h, w), None) if decodable, else (None, reason). Never raises."""
    try:
        if not path.exists():
            return None, "file does not exist"
        if path.stat().st_size == 0:
            return None, "zero-byte file"
        with Image.open(path) as im:
            im.verify()                       # catches truncation / corruption
        with Image.open(path) as im:          # verify() consumes the handle
            return (im.size[1], im.size[0]), None
    except Exception as e:                    # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"


def _read_channel(path, shape):
    """Greyscale plane as float32 in 0..255 at `shape`. Raises on failure."""
    with Image.open(path) as im:
        mode = im.mode
        a = np.asarray(im)
    if a.ndim == 3:                           # already-composited source
        a = a[..., :3].mean(-1)
    a = a.astype(np.float32)
    if mode in ("I", "I;16", "I;16B", "I;16L") or a.max() > 255.0:
        a = a / 257.0                         # 16-bit -> 8-bit, relative intensity kept
    if a.shape != shape:
        a = np.asarray(Image.fromarray(a).resize((shape[1], shape[0]), Image.BILINEAR),
                       dtype=np.float32)
    return a


def _norm_plane(a, name, issues):
    if HPA_NORMALIZE != "percentile":
        return a
    lo, hi = np.percentile(a, HPA_PERCENTILES)
    if hi <= lo:
        issues.append(f"{name}: flat channel (p{HPA_PERCENTILES[0]}=p{HPA_PERCENTILES[1]}"
                      f"={lo:.1f}); left unnormalised")
        return a
    return np.clip((a - lo) / (hi - lo), 0.0, 1.0) * 255.0


def load_channel_folder(folder):
    """HPA-style channel folder -> (PIL RGB, issues). Degrades, never fails."""
    chans, issues = _channel_files(folder)
    if not chans:
        raise FileNotFoundError(f"no red/green/blue/yellow channels in {folder}")

    if len(chans) != len(HPA_CHANNELS):
        missing = [c for c in HPA_CHANNELS if c not in chans]
        issues.append(f"incomplete set: {len(chans)}/4 channels, missing {missing}")

    # ---- probe before reading, so one bad file can't take the sample down ----
    shapes, usable = {}, {}
    for name, f in chans.items():
        shape, reason = _probe(f)
        if shape is None:
            issues.append(f"{name}: unreadable ({f.name}) -- {reason}")
            continue
        shapes[name], usable[name] = shape, f

    if not usable:
        raise RuntimeError(f"no decodable channel images in {folder}")

    ref = max(shapes.values(), key=lambda s: s[0] * s[1])
    if len(set(shapes.values())) > 1:
        issues.append(f"channel shapes differ {shapes}; resampled to {ref}")

    # ---- read, zero-filling anything that fails ----
    planes = {}
    for name in HPA_CHANNELS:
        if name not in usable:
            planes[name] = np.zeros(ref, np.float32)
            continue
        try:
            planes[name] = _norm_plane(_read_channel(usable[name], ref), name, issues)
        except Exception as e:                # noqa: BLE001
            issues.append(f"{name}: decode failed after probe -- "
                          f"{type(e).__name__}: {e}; zero-filled")
            planes[name] = np.zeros(ref, np.float32)

    for name in HPA_CHANNELS:
        if name in usable and not planes[name].any():
            issues.append(f"{name}: decoded but entirely zero")

    red, yellow = planes["red"], planes["yellow"]
    if HPA_R_COMBINE == "sum":
        r = red + yellow
    elif HPA_R_COMBINE == "mean":
        r = (red + yellow) * 0.5
    elif HPA_R_COMBINE == "weighted":
        r = red + HPA_YELLOW_WEIGHT * yellow
    else:
        r = np.maximum(red, yellow)

    rgb = np.stack([np.clip(r, 0, 255),
                    np.clip(planes["green"], 0, 255),
                    np.clip(planes["blue"], 0, 255)], -1).astype(np.uint8)
    img = Image.fromarray(rgb)
    if common.LOADER_VERBOSE:
        print(f"[LOAD] {folder}: {sorted(usable)} -> RGB {img.size} "
              f"(R={HPA_R_COMBINE}(red,yellow), G=green, B=blue, "
              f"norm={HPA_NORMALIZE})", flush=True)
    return img, issues


