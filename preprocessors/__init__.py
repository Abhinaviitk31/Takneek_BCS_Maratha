"""Format preprocessors for the medical VQA eval.

    from preprocessors import load_any_image
    image = load_any_image(path)          # folder or file, any supported type

Supported inputs
    .nii / .nii.gz        -> nii_preprocessor  (informative slice)
    <id>_{red,green,blue,yellow}.png folder
                          -> hpa_preprocessor  (RGB channel composite)
    DICOM series folder / .dcm
                          -> dicom_preprocessor (informative CT slice)
    .png / .jpg / other   -> PIL

Tuning constants live beside the loader they belong to, e.g.
`preprocessors.dicom_preprocessor.DICOM_WINDOW_MODE`.
"""
from .common import LOADER_VERBOSE, warn
from .dispatch import load_any_image, nii_pipeline

__all__ = ["load_any_image", "nii_pipeline", "warn", "LOADER_VERBOSE"]
