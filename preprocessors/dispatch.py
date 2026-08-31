"""Single entry point: any input path -> one PIL RGB image.

Dispatch order matters. A multi-channel fluorescence folder and a DICOM
series folder are both directories, so channels are tested first.

Never raises. A crash costs the whole submission; a blank frame costs one
item. Clean loads are silent; any problem produces exactly one `[WARN]` line.
"""
from __future__ import annotations

import contextlib
import io
from pathlib import Path

from PIL import Image

from .common import warn
from .dicom_preprocessor import HAVE_PYDICOM, is_dicom, load_volume_image
from .hpa_preprocessor import is_channel_folder, load_channel_folder

try:
    from .nii_preprocessor import (
        Modality,
        PreprocessConfig,
        SliceStrategy,
        preprocess_nifti,
    )
    HAVE_NII = True
except ImportError as _e:                            # module or its deps absent
    HAVE_NII = False
    _NII_ERR = _e


# --- NIfTI -------------------------------------------------------------------
NII_MODALITY   = "auto"          # auto | ct | mri
NII_CT_WINDOW  = "soft_tissue"
NII_NUM_SLICES = 1               # predict() takes ONE image; INFORMATIVE top-1
NII_OUTPUT_DIR = None            # None = do not write slices to disk during eval


def nii_pipeline(nifti_path, modality=NII_MODALITY, ct_window=NII_CT_WINDOW,
                 num_slices=NII_NUM_SLICES):
    """NIfTI -> (PIL RGB, issues).

    `preprocess_nifti` returns a LIST of (image, info) pairs and prints a
    six-step progress report, so both are handled here: the list is reduced to
    one image and stdout is captured to keep the one-warning contract.
    """
    issues = []
    config = PreprocessConfig(
        modality=Modality(modality),
        ct_window=ct_window,
        slice_strategy=SliceStrategy.INFORMATIVE,
        num_slices=num_slices,
        output_size=(448, 448),
        output_channels="RGB",
    )
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):            # suppress the [1/6]..[6/6] report
        results = preprocess_nifti(nifti_path, config, output_dir=NII_OUTPUT_DIR)

    if not results:
        raise RuntimeError("preprocess_nifti returned no slices")
    if len(results) > 1:
        # INFORMATIVE re-sorts its top-N back into anatomical order, so the
        # middle element is the most central of the informative set.
        issues.append(f"{len(results)} slices returned; used the middle one")
    img, info = results[len(results) // 2]
    if not isinstance(img, Image.Image):
        raise TypeError(f"preprocess_nifti gave {type(img).__name__}, not a PIL Image")
    return img.convert("RGB"), issues


def _is_nifti(p: Path) -> bool:
    n = p.name.lower()
    return n.endswith(".nii") or n.endswith(".nii.gz")


# --- entry point -------------------------------------------------------------
def load_any_image(path):
    """Replaces `Image.open(...).convert('RGB')` in eval.main()."""
    if path is None:                                 # resolve_image() found nothing
        warn("<unresolved>", ["resolve_image returned None (not found under input_dir)",
                              "substituted a blank 512x512 frame"])
        return Image.new("RGB", (512, 512), (0, 0, 0))

    p = Path(path)
    problems = []

    try:
        if _is_nifti(p):
            if not HAVE_NII:
                raise RuntimeError(f"nii_preprocessor unavailable ({_NII_ERR})")
            img, issues = nii_pipeline(str(p))
            warn(path, problems + issues)
            return img
    except Exception as e:                           # noqa: BLE001
        problems.append(f"nii_pipeline failed ({type(e).__name__}: {e})")

    try:
        if p.is_dir() and is_channel_folder(p):
            img, issues = load_channel_folder(p)
            warn(path, problems + issues)
            return img
    except Exception as e:                           # noqa: BLE001
        problems.append(f"channel loader failed ({type(e).__name__}: {e})")

    try:
        if p.is_dir() or is_dicom(p) or p.suffix.lower() in (".dcm", ".ima"):
            if not HAVE_PYDICOM:
                raise RuntimeError("pydicom unavailable")
            img, issues = load_volume_image(p)
            warn(path, problems + issues)
            return img
    except Exception as e:                           # noqa: BLE001
        problems.append(f"DICOM loader failed ({type(e).__name__}: {e})")

    try:
        img = Image.open(path).convert("RGB")
        warn(path, problems)
        return img
    except Exception as e:                           # noqa: BLE001
        problems.append(f"PIL failed ({type(e).__name__}: {e})")
        problems.append("substituted a blank 512x512 frame")
        warn(path, problems)
        return Image.new("RGB", (512, 512), (0, 0, 0))
