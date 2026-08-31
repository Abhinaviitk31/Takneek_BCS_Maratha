from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Literal, Optional, Sequence

import nibabel as nib
import numpy as np
from PIL import Image
from scipy.ndimage import zoom

# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------

class Modality(Enum):
    CT = "ct"
    MRI = "mri"
    AUTO = "auto"  # try to detect from data range


@dataclass
class WindowPreset:
    """CT windowing preset (Hounsfield Units)."""
    name: str
    center: float
    width: float


# Common CT window presets
CT_WINDOWS = {
    "soft_tissue": WindowPreset("soft_tissue", center=40, width=400),
    "lung":        WindowPreset("lung", center=-600, width=1500),
    "bone":        WindowPreset("bone", center=400, width=1800),
    "brain":       WindowPreset("brain", center=40, width=80),
    "liver":       WindowPreset("liver", center=60, width=150),
    "mediastinum": WindowPreset("mediastinum", center=50, width=350),
    "abdomen":     WindowPreset("abdomen", center=40, width=350),
    "stroke":      WindowPreset("stroke", center=32, width=8),
}


class SliceStrategy(Enum):
    """How to select 2D slices from the 3D volume."""
    ALL         = "all"          # Every slice
    UNIFORM     = "uniform"      # Evenly spaced N slices
    CENTER      = "center"       # Center slice(s) only
    INFORMATIVE = "informative"  # Entropy-based selection
    MULTI_VIEW  = "multi_view"   # Axial + Sagittal + Coronal


@dataclass
class PreprocessConfig:
    """Full configuration for the NIfTI → VLM pipeline."""
    # --- Modality & windowing ---
    modality: Modality = Modality.AUTO
    ct_window: str | WindowPreset = "soft_tissue"
    # Custom window: PreprocessConfig(ct_window=WindowPreset("custom", 50, 300))

    # --- MRI normalization ---
    mri_norm: Literal["zscore", "minmax", "percentile"] = "percentile"
    # percentile clips to [p1, p99] then scales to [0,1] – robust to outliers

    # --- Spatial preprocessing ---
    target_spacing: tuple[float, ...] | None = None
    # e.g., (1.0, 1.0, 1.0) for 1mm isotropic. None = keep original.

    # --- Slice extraction ---
    slice_strategy: SliceStrategy = SliceStrategy.UNIFORM
    num_slices: int = 16            # for UNIFORM / INFORMATIVE
    slice_axis: int = 2             # 0=sagittal, 1=coronal, 2=axial
    skip_empty_slices: bool = True  # drop slices with <5% non-zero area

    # --- Output image ---
    output_size: tuple[int, int] = (448, 448)  # InternVL tile size
    output_channels: Literal["L", "RGB"] = "RGB"
    # "RGB" = replicate grayscale across 3 channels (needed for VLM vision encoder)
    # "L"   = single-channel grayscale

    # --- I/O ---
    output_format: str = "png"  # png or jpg
    jpeg_quality: int = 95

    # --- Multi-window (CT only) ---
    multi_window: bool = False
    # If True, stack 3 windows as R/G/B channels for richer CT representation
    multi_window_presets: tuple[str, str, str] = ("soft_tissue", "lung", "bone")


# ---------------------------------------------------------------------------
# 2. Core Preprocessing Functions
# ---------------------------------------------------------------------------

def load_nifti(path: str | Path) -> tuple[np.ndarray, np.ndarray, dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"NIfTI file not found: {path}")

    img = nib.load(str(path))
    data = img.get_fdata().astype(np.float32)

    # If 4D (e.g., fMRI), take first volume
    if data.ndim == 4:
        warnings.warn(f"4D volume detected, using first time-point. Shape: {data.shape}")
        data = data[..., 0]

    header = img.header
    voxel_sizes = tuple(float(v) for v in header.get_zooms()[:3])

    metadata = {
        "voxel_sizes": voxel_sizes,
        "shape": data.shape,
        "affine": img.affine,
        "data_dtype": str(header.get_data_dtype()),
        "source_file": str(path),
        "intensity_range": (float(np.nanmin(data)), float(np.nanmax(data))),
    }

    return data, img.affine, metadata


def detect_modality(data: np.ndarray) -> Modality:
    """
    Heuristic modality detection based on intensity range.
    CT data is in Hounsfield Units (typically -1024 to ~3000).
    MRI data is typically non-negative with arbitrary scale.
    """
    min_val, max_val = np.nanmin(data), np.nanmax(data)

    if min_val < -500:
        # Likely CT (HU values go below -500 for air/lung)
        return Modality.CT
    else:
        return Modality.MRI


def resample_volume(
    data: np.ndarray,
    current_spacing: tuple[float, ...],
    target_spacing: tuple[float, ...],
    order: int = 1,
) -> np.ndarray:
    zoom_factors = tuple(c / t for c, t in zip(current_spacing, target_spacing))
    resampled = zoom(data, zoom_factors, order=order)
    return resampled


# ---------------------------------------------------------------------------
# 3. Intensity Normalization
# ---------------------------------------------------------------------------

def apply_ct_windowing(
    data: np.ndarray,
    window: WindowPreset,
) -> np.ndarray:
    """
    Apply CT windowing: clip to [center - width/2, center + width/2],
    then normalize to [0, 1].
    """
    lower = window.center - window.width / 2
    upper = window.center + window.width / 2
    clipped = np.clip(data, lower, upper)
    normalized = (clipped - lower) / (upper - lower)
    return normalized


def apply_ct_multi_window(
    data: np.ndarray,
    presets: tuple[str, str, str],
) -> np.ndarray:
    channels = []
    for name in presets:
        if name not in CT_WINDOWS:
            raise ValueError(f"Unknown CT window preset: {name}. "
                             f"Available: {list(CT_WINDOWS.keys())}")
        channels.append(apply_ct_windowing(data, CT_WINDOWS[name]))

    return np.stack(channels, axis=-1)


def normalize_mri(
    data: np.ndarray,
    method: Literal["zscore", "minmax", "percentile"] = "percentile",
    mask_zeros: bool = True,
) -> np.ndarray:
    if mask_zeros:
        mask = data > 0
        if mask.sum() == 0:
            mask = np.ones_like(data, dtype=bool)
    else:
        mask = np.ones_like(data, dtype=bool)

    if method == "zscore":
        mean_val = data[mask].mean()
        std_val = data[mask].std()
        if std_val < 1e-8:
            return np.zeros_like(data)
        normalized = (data - mean_val) / std_val
        # Clip to [-3, 3] and rescale to [0, 1]
        normalized = np.clip(normalized, -3, 3)
        normalized = (normalized + 3) / 6.0

    elif method == "minmax":
        min_val = data[mask].min()
        max_val = data[mask].max()
        if max_val - min_val < 1e-8:
            return np.zeros_like(data)
        normalized = (data - min_val) / (max_val - min_val)
        normalized = np.clip(normalized, 0, 1)

    elif method == "percentile":
        p1 = np.percentile(data[mask], 1)
        p99 = np.percentile(data[mask], 99)
        if p99 - p1 < 1e-8:
            return np.zeros_like(data)
        normalized = np.clip(data, p1, p99)
        normalized = (normalized - p1) / (p99 - p1)

    else:
        raise ValueError(f"Unknown MRI normalization method: {method}")

    return normalized.astype(np.float32)


# ---------------------------------------------------------------------------
# 4. Slice Extraction Strategies
# ---------------------------------------------------------------------------

def _slice_entropy(slice_2d: np.ndarray, bins: int = 64) -> float:
    """Compute Shannon entropy of a 2D slice (higher = more informative)."""
    # Quantize to bins
    quantized = np.digitize(slice_2d.ravel(), np.linspace(0, 1, bins + 1)) - 1
    counts = np.bincount(quantized, minlength=bins)
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    return -np.sum(probs * np.log2(probs))


def _is_empty_slice(slice_2d: np.ndarray, threshold: float = 0.05) -> bool:
    """Check if a slice is mostly empty (< threshold fraction non-zero)."""
    non_zero_ratio = np.count_nonzero(slice_2d) / slice_2d.size
    return non_zero_ratio < threshold


def extract_slices(
    volume: np.ndarray,
    config: PreprocessConfig,
) -> list[tuple[np.ndarray, dict]]:

    strategy = config.slice_strategy
    axis = config.slice_axis
    n_slices_total = volume.shape[axis] if volume.ndim == 3 else volume.shape[axis]

    results = []

    if strategy == SliceStrategy.MULTI_VIEW:
        # Extract center slice from all 3 orthogonal planes
        view_names = ["sagittal", "coronal", "axial"]
        for ax, name in enumerate(view_names):
            mid = volume.shape[ax] // 2
            slc = _take_slice(volume, ax, mid)
            results.append((slc, {"axis": ax, "index": mid, "view": name}))
        return results

    # Determine which slice indices to extract
    if strategy == SliceStrategy.ALL:
        indices = list(range(n_slices_total))

    elif strategy == SliceStrategy.CENTER:
        mid = n_slices_total // 2
        half = max(config.num_slices // 2, 1)
        indices = list(range(max(0, mid - half), min(n_slices_total, mid + half)))

    elif strategy == SliceStrategy.UNIFORM:
        indices = np.linspace(0, n_slices_total - 1, config.num_slices, dtype=int).tolist()

    elif strategy == SliceStrategy.INFORMATIVE:
        # Score every slice by entropy, pick top-N
        scores = []
        for i in range(n_slices_total):
            slc = _take_slice(volume, axis, i)
            # For multi-channel, compute entropy on mean
            if slc.ndim == 3:
                slc_gray = slc.mean(axis=-1)
            else:
                slc_gray = slc
            entropy = _slice_entropy(slc_gray)
            scores.append((i, entropy))
        scores.sort(key=lambda x: x[1], reverse=True)
        indices = sorted([s[0] for s in scores[: config.num_slices]])

    else:
        raise ValueError(f"Unknown slice strategy: {strategy}")

    # Extract slices
    view_names_map = {0: "sagittal", 1: "coronal", 2: "axial"}
    for idx in indices:
        slc = _take_slice(volume, axis, idx)
        if config.skip_empty_slices:
            if slc.ndim == 3:
                check = slc.mean(axis=-1)
            else:
                check = slc
            if _is_empty_slice(check):
                continue
        results.append((
            slc,
            {"axis": axis, "index": idx, "view": view_names_map.get(axis, f"axis{axis}")},
        ))

    return results


def _take_slice(volume: np.ndarray, axis: int, index: int) -> np.ndarray:
    if axis == 0:
        return volume[index, :, :] if volume.ndim == 3 else volume[index, :, :, :]
    elif axis == 1:
        return volume[:, index, :] if volume.ndim == 3 else volume[:, index, :, :]
    elif axis == 2:
        return volume[:, :, index] if volume.ndim == 3 else volume[:, :, index, :]
    else:
        raise ValueError(f"Invalid axis: {axis}")


# ---------------------------------------------------------------------------
# 5. Slice → PIL Image Conversion
# ---------------------------------------------------------------------------

def slice_to_pil(
    slice_2d: np.ndarray,
    output_size: tuple[int, int] = (448, 448),
    output_channels: Literal["L", "RGB"] = "RGB",
) -> Image.Image:
    # Scale to uint8
    if slice_2d.ndim == 2:
        img_uint8 = (np.clip(slice_2d, 0, 1) * 255).astype(np.uint8)
        pil_img = Image.fromarray(img_uint8, mode="L")
    elif slice_2d.ndim == 3 and slice_2d.shape[-1] == 3:
        img_uint8 = (np.clip(slice_2d, 0, 1) * 255).astype(np.uint8)
        pil_img = Image.fromarray(img_uint8, mode="RGB")
    else:
        raise ValueError(f"Unexpected slice shape: {slice_2d.shape}")

    # Convert channels
    if output_channels == "RGB" and pil_img.mode == "L":
        pil_img = pil_img.convert("RGB")  # Replicates gray → R=G=B
    elif output_channels == "L" and pil_img.mode == "RGB":
        pil_img = pil_img.convert("L")

    # Resize with high-quality resampling
    pil_img = pil_img.resize(output_size, Image.LANCZOS)

    return pil_img


# ---------------------------------------------------------------------------
# 6. Full Pipeline
# ---------------------------------------------------------------------------

def preprocess_nifti(
    nifti_path: str | Path,
    config: PreprocessConfig | None = None,
    output_dir: str | Path | None = None,
) -> list[tuple[Image.Image, dict]]:

    if config is None:
        config = PreprocessConfig()

    nifti_path = Path(nifti_path)

    # --- Step 1: Load ---
    print(f"[1/6] Loading {nifti_path.name} ...")
    data, affine, meta = load_nifti(nifti_path)
    print(f"       Shape: {meta['shape']}, Voxel sizes: {meta['voxel_sizes']}")
    print(f"       Intensity range: [{meta['intensity_range'][0]:.1f}, {meta['intensity_range'][1]:.1f}]")

    # --- Step 2: Detect modality ---
    modality = config.modality
    if modality == Modality.AUTO:
        modality = detect_modality(data)
    print(f"[2/6] Modality: {modality.value.upper()}")

    # --- Step 3: Resample (optional) ---
    if config.target_spacing is not None:
        print(f"[3/6] Resampling: {meta['voxel_sizes']} → {config.target_spacing} ...")
        data = resample_volume(data, meta["voxel_sizes"], config.target_spacing)
        print(f"       New shape: {data.shape}")
    else:
        print(f"[3/6] Resampling: skipped (keeping original spacing)")

    # --- Step 4: Intensity normalization ---
    print(f"[4/6] Normalizing intensities ...")
    if modality == Modality.CT:
        if config.multi_window:
            print(f"       Multi-window mode: {config.multi_window_presets}")
            volume = apply_ct_multi_window(data, config.multi_window_presets)
        else:
            window = config.ct_window
            if isinstance(window, str):
                if window not in CT_WINDOWS:
                    raise ValueError(f"Unknown CT window: {window}. "
                                     f"Available: {list(CT_WINDOWS.keys())}")
                window = CT_WINDOWS[window]
            print(f"       CT window: {window.name} (C={window.center}, W={window.width})")
            volume = apply_ct_windowing(data, window)
    else:
        print(f"       MRI normalization: {config.mri_norm}")
        volume = normalize_mri(data, method=config.mri_norm)

    # --- Step 5: Slice extraction ---
    print(f"[5/6] Extracting slices (strategy={config.slice_strategy.value}) ...")
    slices = extract_slices(volume, config)
    print(f"       Extracted {len(slices)} slices")

    # --- Step 6: Convert to PIL ---
    print(f"[6/6] Converting to {config.output_channels} images ({config.output_size[0]}×{config.output_size[1]}) ...")
    results = []
    for slice_2d, info in slices:
        pil_img = slice_to_pil(
            slice_2d,
            output_size=config.output_size,
            output_channels=config.output_channels,
        )
        info["source_file"] = str(nifti_path)
        info["modality"] = modality.value
        results.append((pil_img, info))

    # --- Optional: save to disk ---
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = nifti_path.stem.replace(".nii", "")
        for i, (img, info) in enumerate(results):
            fname = f"{stem}__{info['view']}_slice{info['index']:04d}.{config.output_format}"
            fpath = output_dir / fname
            if config.output_format == "jpg":
                img.save(fpath, quality=config.jpeg_quality)
            else:
                img.save(fpath)
        print(f"       Saved {len(results)} images to {output_dir}")

    return results


# ---------------------------------------------------------------------------
# 7. Batch Processing
# ---------------------------------------------------------------------------

# def preprocess_batch(
#     nifti_dir: str | Path,
#     config: PreprocessConfig | None = None,
#     output_dir: str | Path | None = None,
#     pattern: str = "*.nii*",
# ) -> dict[str, list[tuple[Image.Image, dict]]]:

#     nifti_dir = Path(nifti_dir)
#     all_files = sorted(nifti_dir.glob(pattern))
#     print(f"Found {len(all_files)} NIfTI files in {nifti_dir}")

#     all_results = {}
#     for fpath in all_files:
#         sub_output = None
#         if output_dir:
#             sub_output = Path(output_dir) / fpath.stem.replace(".nii", "")
#         try:
#             result = preprocess_nifti(fpath, config, sub_output)
#             all_results[fpath.name] = result
#             print(f"  ✓ {fpath.name}: {len(result)} slices")
#         except Exception as e:
#             print(f"  ✗ {fpath.name}: {e}")
#             all_results[fpath.name] = []

#     return all_results




