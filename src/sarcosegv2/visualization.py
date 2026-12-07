from pathlib import Path

import SimpleITK as sitk

from sarcosegv2.data_models import Centroid

# Label colors based on glasbey_bw palette from colorcet
# first label is placeholder, otherwise label colors woulbd be shifted by 1 label upwards
# due to SimpleITK/ITK's implementation of LabelOverlay, applying label 1 color to the last label in image
SPINE_COLORS_BY_LABEL = {
    0: (0, 0, 0),  # placeholder
    1: (215, 0, 0),  # vertebrae_C1 #D70000
    2: (140, 60, 255),  # vertebrae_C2 #8C3CFF
    3: (2, 136, 0),  # vertebrae_C3 #028800
    4: (0, 172, 199),  # vertebrae_C4 #00ACC7
    5: (152, 255, 0),  # vertebrae_C5 #98FF00
    6: (255, 127, 209),  # vertebrae_C6 #FF7FD1
    7: (108, 0, 79),  # vertebrae_C7 #6C004F
    8: (255, 165, 48),  # vertebrae_T1 #FFA530
    9: (0, 0, 157),  # vertebrae_T2 #00009D
    10: (134, 112, 104),  # vertebrae_T3 #867068
    11: (0, 73, 66),  # vertebrae_T4 #004942
    12: (79, 42, 0),  # vertebrae_T5 #4F2A00
    13: (0, 253, 207),  # vertebrae_T6 #00FDCF
    14: (188, 183, 255),  # vertebrae_T7 #BCB7FF
    15: (149, 180, 122),  # vertebrae_T8 #95B47A
    16: (192, 4, 185),  # vertebrae_T9 #C004B9
    17: (37, 102, 162),  # vertebrae_T10 #2566A2
    18: (40, 0, 65),  # vertebrae_T11 #280041
    19: (220, 179, 175),  # vertebrae_T12 #DCB3AF
    20: (254, 245, 144),  # vertebrae_L1 #FEF590
    21: (107, 76, 138),  # vertebrae_L2 #6B4C8A
    22: (164, 124, 0),  # vertebrae_L3 #A47C00
    23: (255, 113, 102),  # vertebrae_L4 #FF7166
    24: (63, 129, 110),  # vertebrae_L5 #3F816E
}


TISSUE_COLORS = [
    [111, 184, 210],  # imat, #6FB8D2
    [255, 80, 80],  # muscle, #FF5050
    [101, 197, 72],  # sat, #65C548
    [241, 236, 93],  # vat, #F1EC5D
]

BORDER_MARGIN = 100
LINE_WIDTH = 1
LINE_COLOR = (255, 255, 0)
CT_BONE_WINDOW = (-100, 900)
CT_SOFT_TISSUE_WINDOW = (-135, 215)


def overlay_spine_mask(
    ct_volume: sitk.Image,
    spine_mask: sitk.Image,
    centroid: Centroid,
    output_dir: Path,
):
    """
    body_centroid: 2D -> 3D array is done only here, instead of directly in get_vertebre_body_centroid().
    Body vertebrae needs to be separated from vertebrae/spine processes as individual islands in sagittal view,
    to accurately compute body centroid.

    """

    ct_volume = sitk.DICOMOrient(ct_volume, "LPS")
    spine_mask = sitk.DICOMOrient(spine_mask, "LPS")

    iso_ct_volume = resample_image_isotropic(ct_volume, sitk.sitkLinear, -1000)
    iso_spine_mask = resample_image_isotropic(spine_mask, sitk.sitkNearestNeighbor, 0)

    iso_centroid = resample_centroid_to_iso(ct_volume, iso_ct_volume, centroid)

    # slice images into [volume, mask] pairs per anatomical plane/view
    sagittal_views = [
        sitk.Cast(
            sitk.IntensityWindowing(
                iso_ct_volume[iso_centroid[0], ...], *CT_BONE_WINDOW
            ),
            sitk.sitkUInt8,
        ),
        iso_spine_mask[iso_centroid[0], ...],
    ]
    coronal_views = [
        sitk.Cast(
            sitk.IntensityWindowing(
                iso_ct_volume[:, iso_centroid[1], :], *CT_BONE_WINDOW
            ),
            sitk.sitkUInt8,
        ),
        iso_spine_mask[:, iso_centroid[1], :],
    ]

    colormap = [
        channel for color in SPINE_COLORS_BY_LABEL.values() for channel in color
    ]

    sagittal = sitk.LabelOverlay(
        sagittal_views[0], sagittal_views[1], colormap=colormap
    )
    coronal = sitk.LabelOverlay(coronal_views[0], coronal_views[1], colormap=colormap)

    z_index = iso_centroid[-1]

    x1, x2 = (0 + BORDER_MARGIN, coronal.GetSize()[0] - BORDER_MARGIN)
    y1, y2 = (z_index, z_index + LINE_WIDTH)

    # for x in range(x1, x2):
    #     for y in range(y1, y2):
    #         coronal.SetPixel((x, y), line_color)

    for x in range(x1, x2):
        for y in range(y1, y2):
            sagittal.SetPixel((x, y), LINE_COLOR)

    coronal = sitk.Flip(coronal, [False, True])
    sagittal = sitk.Flip(sagittal, [False, True])

    sitk.WriteImage(coronal, output_dir.joinpath("spine_coronal_overlay.png"))
    sitk.WriteImage(sagittal, output_dir.joinpath("spine_sagittal_overlay.png"))


def overlay_tissue_mask(
    tissue_volume: sitk.Image,
    tissue_mask: sitk.Image,
    output_dir: Path,
):

    colormap = [channel for color in TISSUE_COLORS for channel in color]
    tissue_windowed = sitk.Cast(
        sitk.IntensityWindowing(tissue_volume, *CT_SOFT_TISSUE_WINDOW), sitk.sitkUInt8
    )
    tissue_overlay = sitk.LabelOverlay(
        tissue_windowed,
        tissue_mask,
        opacity=0.75,
        colormap=colormap,
    )

    sitk.WriteImage(tissue_windowed, output_dir.joinpath("tissue_slice.png"))
    sitk.WriteImage(tissue_overlay, output_dir.joinpath("tissue_overlay.png"))


def resample_image_isotropic(image, interpolator, default_value=0) -> sitk.Image:
    original_spacing = image.GetSpacing()

    if all(spc == original_spacing[0] for spc in original_spacing):
        return sitk.Image(image)

    original_size = image.GetSize()
    min_spacing = min(original_spacing)
    new_spacing = [min_spacing] * image.GetDimension()
    new_size = [
        round(osz * ospc / min_spacing)
        for osz, ospc in zip(original_size, original_spacing)
    ]
    new_direction = image.GetDirection()
    new_origin = image.GetOrigin()

    return sitk.Resample(
        image,
        new_size,
        sitk.Transform(),
        interpolator,
        new_origin,
        new_spacing,
        new_direction,
        default_value,
        image.GetPixelID(),
    )


def resample_centroid_to_iso(
    original_image: sitk.Image, iso_image: sitk.Image, centroid: Centroid
):
    phys_point = original_image.TransformIndexToPhysicalPoint(
        [i for i in centroid.__dict__.values()]
    )
    return iso_image.TransformPhysicalPointToIndex(phys_point)
