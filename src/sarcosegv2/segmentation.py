from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from os import getenv
from pathlib import Path
from time import perf_counter

import SimpleITK as sitk
from loguru import logger as log
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from totalsegmentator.python_api import totalsegmentator

from sarcosegv2 import visualization
from sarcosegv2._types import StrPath
from sarcosegv2.data_io import read_from_json, write_to_json
from sarcosegv2.data_models import (
    Centroid,
    SegmentationTime,
    SeriesMetadata,
    SeriesResult,
    SeriesSegmentationStatus,
    StudyMetadata,
    # Result,
    # SegmentationFailureState,
    StudyResult,
)
from sarcosegv2.labels import TISSUE_HU_RANGES, TISSUE_LABEL_BY_NAME, VERTEBRAE_LABELS

MAZUROWSKI_TISSUE_MODEL = "models/mazurowski_muscle_fat"


class SegmentationError(Exception):
    """
    Base class for segmentation runtime errors.
    """

    pass


# @dataclass(repr=False)
# class SeriesSegmentationFailure:
#     series: str | None
#     reason: FailureReason
#     detail: str = ""


@lru_cache(maxsize=1)
def get_tissue_predictor(
    model_path: StrPath = MAZUROWSKI_TISSUE_MODEL,
) -> nnUNetPredictor:
    predictor = nnUNetPredictor()
    predictor.initialize_from_trained_model_folder(str(model_path), use_folds=(5,))
    log.debug(f"Loaded nnUNet model from `{model_path}`")
    return predictor


@contextmanager
def timed_step(durations: SegmentationTime, step_name: str):
    t0 = perf_counter()
    try:
        yield
    finally:
        setattr(durations, step_name, perf_counter() - t0)


@dataclass
class SegImages:
    ct_volume: sitk.Image
    tissue_volume: sitk.Image
    spine_mask: sitk.Image
    tissue_mask: sitk.Image


def segment_study(
    input_dir: StrPath, output_dir: StrPath, study_case: StudyMetadata | None = None
) -> StudyResult | None:
    """
    Convenience function for running all segmentation parts, including metrics computation and mask visualization:
    CT -> segment spine -> extract tissue slice -> segment tissues -> compute metrics -> overlay masks.

    Parameters
    ----------
    input_dir : StrPath
        Input study directory containing NifTI CT volume to segment.
    output_dir : StrPath
        Output study directory to store segmentation results - mask images, metrics files, overlay images.
    study_case : StudyMetadata | None = None
        Study information required during segmentation. If None, `StudyMetadata` is constructed from `study.json` file in <input_dir>.

    Returns
    -------
    tuple[StudySegmentationResult, list[SegmentationFailureState]]
        Tuple of segmentation result and list of series that failed during segmentation.
    """

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if study_case is None:
        study_metadata_file = input_dir.joinpath("study.json")
        if not study_metadata_file.exists():
            log.error(
                f"Required `{study_metadata_file}` file for segmentation not found"
            )
            return None

        study_case = StudyMetadata.from_mapping(read_from_json(study_metadata_file))

    if len(study_case.series) == 0:
        log.warning(
            f"No series to segment for case {study_case.participant} - {study_case.study_uid}"
        )
        return None
    # nifti_files = list(input_dir.rglob("input_volume.nii.gz"))

    # log.debug(
    #     f"Found {len(nifti_files)} volumes for spine segmentation in `{input_dir}`"
    # )
    # if len(nifti_files) == 0:
    #     log.error(
    #         f"Case {study_case.participant} - {study_case.study_uid} found at `{input_dir}`"
    #     )

    study_result = StudyResult.from_study_metadata(study_case)
    log.info(
        f"Segmenting study case {study_result.participant} - {study_case.study_uid}"
    )

    # load predictor here, because first tissue segmentation with loading model would include model load time
    predictor = get_tissue_predictor()

    # failed: list[SegmentationFailureState] = []
    for series_name in study_case.series:
        series_dir = Path(input_dir).joinpath(series_name)
        series_result = SeriesResult(series_name)

        series_metadata = SeriesMetadata.from_mapping(
            read_from_json(series_dir.joinpath("series.json"))
        )

        if series_metadata is None:
            log.error(
                f"No matching series metadata for nifti file `{series_dir}` found"
            )
            series_result.status = SeriesSegmentationStatus.SeriesMetadataFileNotFound
            study_result.series[series_name] = series_result
            # failed.append(
            #     SegmentationFailureState(
            #         study_result.participant,
            #         study_result.study_uid,
            #         series_dir.name,
            #         Result.SeriesMetadataNotFound,
            #     )
            # )
            continue

        nifti_file = Path(series_dir).joinpath("input_volume.nii.gz")
        if not nifti_file.exists():
            log.error(
                f"CT NifTI file not found for {study_result.participant} - {series_result.series_name}"
            )
            series_result.status = SeriesSegmentationStatus.NiftiFileNotFound
            study_result.series[series_name] = series_result
            continue

        log.info(f"Segmenting spine for {study_case.participant} - {series_name}")
        series_result.series_uid = series_metadata.series_uid

        # ------ SEGMENTATION ------
        # FIXME: figure out a better return type than SegImages | None and better handling
        seg_result = segment_ct(nifti_file, series_dir, predictor)

        if isinstance(seg_result, SeriesSegmentationStatus):
            series_result.status = seg_result
            study_result.series[series_name] = series_result
            # failed.append(
            #     SegmentationFailureState(
            #         study_result.participant,
            #         study_result.study_uid,
            #         series_name,
            #         seg_result,
            #     )
            # )
            continue

        log.debug("Computing metrics...")
        seg_images, centroid, durations = seg_result
        series_result.vertebrae_centroid = centroid
        series_result.durations = durations

        # ------ METRICS COMPUTATION ------
        series_result.compute_tissue_metrics(
            seg_images.tissue_volume,
            seg_images.tissue_mask,
            study_result.patient_height,
        )

        log.debug("Setting other series related results...")
        # ------ OTHER SERIES RESULT STUFF ------
        series_result.volume_z_size = seg_images.ct_volume.GetDepth()
        series_result.ct_pixel_spacing = seg_images.ct_volume.GetSpacing()
        series_result.set_l3_tube_current(series_dir)

        # ------ MASK OVERLAY ------
        # NOTE: check this works as intended!!
        log.debug("Creating mask overlays...")
        visualization.overlay_spine_mask(
            seg_images.ct_volume,
            seg_images.spine_mask,
            series_result.vertebrae_centroid,
            series_dir,
        )
        visualization.overlay_tissue_mask(
            seg_images.tissue_volume, seg_images.tissue_mask, series_dir
        )

        series_result.status = SeriesSegmentationStatus.Complete

        study_result.series[series_name] = series_result
        log.debug(f"Finished series segmentation `{series_name}`")

        filepath = series_dir.joinpath("segmentation_result.json")
        write_to_json(series_result.to_mapping(), filepath)

    failed_series_num = sum(
        series.status != SeriesSegmentationStatus.Complete
        for series in study_result.series.values()
    )

    study_result.resolve_status()

    log.info(f"Case {study_case.participant} (study_uid {study_case.study_uid}):")
    log.info(
        f"Total NifTI files {len(study_case.series)}, completed {len(study_case.series) - failed_series_num}, failed {failed_series_num}"
    )

    return study_result


def segment_ct(
    ct_volume_path: StrPath,
    series_dir: StrPath,
    predictor: nnUNetPredictor,
) -> tuple[SegImages, Centroid, SegmentationTime] | SeriesSegmentationStatus:
    durations = SegmentationTime()
    # ------ SPINE SEGMENTATION ------
    spine_mask_path = Path(series_dir).joinpath("spine_mask.nii.gz")
    try:
        with timed_step(durations, "spine_s"):
            segment_spine(ct_volume_path, spine_mask_path)
    except SegmentationError as exc:
        return SeriesSegmentationStatus.SpineSegmentationFail

    ct_volume = sitk.ReadImage(ct_volume_path)
    spine_mask = sitk.ReadImage(spine_mask_path)

    # ------ EXTRACT SLICES ------
    tissue_slice_path = Path(series_dir).joinpath("tissue_slice.nii.gz")
    centroid = extract_slices(ct_volume, spine_mask, tissue_slice_path)
    if centroid is None:
        return SeriesSegmentationStatus.VertebraeLabelMissing

    # ------ TISSUE SEGMENTATION ------
    # TODO: remove after verifying predictor preload works
    # predictor = get_tissue_predictor()
    tissue_mask_path = Path(series_dir).joinpath("tissue_mask.nii.gz")
    try:
        with timed_step(durations, "tissue_s"):
            segment_tissues(tissue_slice_path, tissue_mask_path, predictor)
    except SegmentationError:
        log.exception(f"Failed tissue segmentation for `{ct_volume_path}`")
        return SeriesSegmentationStatus.TissueSegmentationFail

    # ------ TISSUE POSTPROCESS ------
    tissue_mask_pp_path = tissue_mask_path.parent.joinpath("tissue_mask_pp.nii.gz")
    with timed_step(durations, "postprocess_s"):
        postprocess_tissue_mask(
            tissue_slice_path, tissue_mask_path, tissue_mask_pp_path
        )

    return (
        SegImages(
            ct_volume,
            sitk.ReadImage(tissue_slice_path),
            spine_mask,
            sitk.ReadImage(tissue_mask_pp_path),
        ),
        centroid,
        durations,
    )


def segment_spine(
    input_nifti: StrPath,
    output_nifti: StrPath,
):
    debug = getenv("DEBUG")
    is_verbose = True if debug else False

    log.debug(f"Segmenting spine of `{input_nifti}`")
    try:
        totalsegmentator(
            input_nifti,
            output_nifti,
            ml=True,
            task="vertebrae_pp_refined",
            quiet=not is_verbose,  # inverse the verbosity
            verbose=is_verbose,
            debug=is_verbose,
            device="gpu",
        )
    except Exception as err:
        raise SegmentationError(f"Spine segmentation failed for {input_nifti}") from err


def segment_tissues(
    tissue_slice_path: StrPath,
    tissue_mask_path: StrPath | None = None,
    predictor: nnUNetPredictor | None = None,
) -> float | None:
    tissue_slice_path = Path(tissue_slice_path)
    if tissue_mask_path:
        tissue_mask_path = Path(tissue_mask_path)
    else:
        # FIXME: verify correct path pointing
        # figure out better of way of accepting StrPath | sitk.Image - or accept only StrPath
        # includes extract_slices(), segment_tissues(), segment_spine(), postprocess_tissue_mask()
        tissue_mask_path = tissue_slice_path.parent.joinpath("tissue_mask.nii.gz")

    if predictor is None:
        predictor = get_tissue_predictor()

    log.debug(f"Segmenting tissues of `{tissue_slice_path}`")
    start = perf_counter()
    try:
        predictor.predict_from_files(
            list_of_lists_or_source_folder=[[str(tissue_slice_path)]],
            output_folder_or_list_of_truncated_output_files=[str(tissue_mask_path)],
        )
    except RuntimeError as err:
        log.exception("Tissue segmentation failed:")
        log.exception(f"{err}")
        return None
    elapsed = perf_counter() - start
    log.debug(f"Tissue segmentation finished in {elapsed:.4f}")
    log.debug(f"Segmented tissue masks written to `{tissue_mask_path}`")
    return elapsed


def extract_slices(
    ct_volume: StrPath | sitk.Image,
    spine_mask: StrPath | sitk.Image,
    output_tissue_slice: StrPath | None = None,
) -> Centroid | None:
    """
    Extract slice from CT volume at vertebrae body centroid z-index (axial plane).
    """

    if isinstance(ct_volume, (str, Path)):
        ct_volume = sitk.ReadImage(ct_volume)
    if isinstance(spine_mask, (str, Path)):
        spine_mask = sitk.ReadImage(spine_mask)
    if output_tissue_slice:
        output_tissue_slice = Path(output_tissue_slice)
    else:
        output_tissue_slice = Path.cwd().joinpath("tissue_slice.nii.gz")

    centroid = find_vertebrae_body_centroid(
        spine_mask, VERTEBRAE_LABELS["vertebrae_L3"]
    )

    if centroid is None:
        return centroid

    # tissue segmentation only requires the single slice at centroid index
    # NOTE: try tissue segmentation with full vertebrae body and then extract centroid slice
    # Compare any difference in duration, mask quality/precision
    tissue_slice = ct_volume[..., centroid.z : centroid.z + 1]

    if output_tissue_slice.exists():
        log.warning(f"Overwriting `{output_tissue_slice}`")

    sitk.WriteImage(tissue_slice, output_tissue_slice)
    log.info(f"Written tissue slice (at index {centroid}) into `{output_tissue_slice}`")

    return centroid


def find_vertebrae_body_centroid(
    spine_mask: sitk.Image, vertebrae_label: int
) -> Centroid | None:
    """
    Return centroid coordinates in voxel space of vertebrae body for given label value.
    """
    stats_filter = sitk.LabelShapeStatisticsImageFilter()
    stats_filter.Execute(spine_mask)

    if vertebrae_label not in stats_filter.GetLabels():
        log.error(f"Mask label vertebrae_L3 (label {vertebrae_label}) not found")
        return None

    phys_coords = stats_filter.GetCentroid(vertebrae_label)
    return Centroid(*spine_mask.TransformPhysicalPointToIndex(phys_coords))


def postprocess_tissue_mask(
    tissue_slice: StrPath, tissue_mask: StrPath, output_pp_mask: StrPath | None = None
):
    """
    Relabel IMAT and VAT masks within specific HU range:
    `muscle` mask labels with HU values within (-190, -30) (both inclusive) replaced with `imat` mask label.
    `vat` mask labels with HU values greater than -51 (exclusive) replaced with 0.

    Both relabeling preceeded with morphological BinaryOpeningByReconstruction step to remove small objects/blobs.
    Uses structuring element sitkBall of size 1.
    """

    tissue_mask = Path(tissue_mask)

    imat_hu_range = TISSUE_HU_RANGES["imat"]
    vat_hu_range = TISSUE_HU_RANGES["vat"]

    mask_image = sitk.ReadImage(tissue_mask)
    tissue_image = sitk.ReadImage(tissue_slice)

    # During testing identified mismatch between mask-tissue span in physical space.
    # Resample to make sure both images occupy same physical space.
    if mask_image.GetOrigin() != tissue_image.GetOrigin():
        log.warning(
            "Mask and tissue images do not occupy same physical space, resampling mask..."
        )

        mask_image = sitk.Resample(
            mask_image,
            referenceImage=tissue_image,
            interpolator=sitk.sitkNearestNeighbor,
            defaultPixelValue=0,
            outputPixelType=mask_image.GetPixelID(),
        )

    imat_thresh = (imat_hu_range[0] <= tissue_image <= imat_hu_range[1]) & (
        mask_image == TISSUE_LABEL_BY_NAME["muscle"]
    )
    imat_thresh = sitk.BinaryOpeningByReconstruction(imat_thresh)
    mask_image[imat_thresh] = TISSUE_LABEL_BY_NAME["imat"]

    non_vat_thresh = (tissue_image > vat_hu_range[1]) * (
        mask_image == TISSUE_LABEL_BY_NAME["vat"]
    )
    non_vat_thresh = sitk.BinaryOpeningByReconstruction(non_vat_thresh)
    mask_image[non_vat_thresh] = 0

    if output_pp_mask is None:
        output_pp_mask = tissue_mask.parent.joinpath("tissue_mask_pp.nii.gz")
    sitk.WriteImage(mask_image, output_pp_mask)
    log.info(f"Written postprocessed mask to `{output_pp_mask}`")
