import argparse
from collections.abc import Iterable
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import polars as pl
from loguru import logger as log
from xlsxwriter import Workbook

from sarcosegv2._types import StrPath
from sarcosegv2.cli.sarcoseg import validate_study_cases_file
from sarcosegv2.data_io import read_from_json, read_study_cases_list
from sarcosegv2.data_models import StudyMetadata

DEFAULT_EXCLUDED_FILES = (
    "dataset.json",
    "plans.json",
    "predict_from_raw_data_args.json",
    "inst_num_currents.json",
)

COLUMN_ORDER = [
    "participant",
    "study_uid",
    "preprocess_status",
    "patient_height",
    "series_name",
    "series_uid",
    "series_number",
    "description",
    "contrast_phase",
    "contrast_type",
    "convolution_kernel",
    "slice_thickness",
    "slice_count",
    "irradiation_event_uid",
    "kilo_voltage_peak",
    "mean_tube_current",
    "mean_ctdi_vol",
    "dose_length_product",
    "segment_status",
    "vertebrae_centroid_xyz",
    "area_cm2_sat",
    "area_cm2_vat",
    "area_cm2_imat",
    "area_cm2_muscle",
    "mean_hu_sat",
    "mean_hu_vat",
    "mean_hu_imat",
    "mean_hu_muscle",
    "skeletal_muscle_index",
    "ct_pixel_spacing_xyz",
    "l3_tube_current",
    "duration_spine_s",
    "duration_tissue_s",
    "duration_postprocess_s",
]


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        "sarcoseg-util",
        description="A sarcoseg script for various utilities",
    )
    subparsers = parser.add_subparsers()

    # ----- ZIP parser -----
    zp = subparsers.add_parser(
        "zip-results", help="Zip individual segmentation case directories"
    )
    zp.set_defaults(func=zip_study_dir)
    zp.add_argument(
        "--include-ct-volume",
        action="store_true",
        help="Include input_volume.nii.gz alongside other files",
        default=False,
    )

    # ----- Collect results parser -----
    cp = subparsers.add_parser(
        "collect-results",
        help="Collect preprocessing and segmentation results into one excel file",
    )
    cp.set_defaults(func=collect_results)
    cp.add_argument(
        "-sh",
        "--sheet-per-contrast",
        action="store_true",
        help="Separate results into sheets per contrast phase",
    )
    cp.add_argument(
        "-o",
        "--output-file",
        type=validate_filepath,
        help="Output file path with optional extension, defaults to clinical_segmentation_results.csv",
    )
    cp.add_argument(
        "-s",
        "--study-cases",
        type=validate_study_cases_file,
        help="Collect results cases within given file, requires columns `participant` and `study_uid`",
    )

    parser.add_argument(
        "-r",
        "--results-dir",
        type=Path,
        help="Path to output directory with segmentation cases",
    )

    return parser.parse_args()


def main():
    args = get_args()
    args.func(args)


def zip_study_dir(args: argparse.Namespace) -> Path:

    study_dir = Path(args.results_dir)
    zip_dirpath = study_dir.with_name(study_dir.name).with_suffix(".zip")
    to_exclude = (
        DEFAULT_EXCLUDED_FILES
        if args.include_ct_volume
        else list(DEFAULT_EXCLUDED_FILES) + ["input_volume.nii.gz"]
    )

    with ZipFile(zip_dirpath, "w", compression=ZIP_DEFLATED) as zipf:
        files = [file for file in study_dir.rglob(("*")) if file.name not in to_exclude]
        [zipf.write(file, file.relative_to(study_dir.parent)) for file in files]
    return zip_dirpath


def collect_results(args: argparse.Namespace):
    results_dir = Path(args.results_dir)
    dirpaths = glob_study_dirs(results_dir, args.study_cases)

    frames = []
    for d in dirpaths:
        meta = StudyMetadata.from_mapping(read_from_json(d.joinpath("study.json")))
        study_df = pl.DataFrame(meta.to_mapping()).rename(
            {"series": "series_name", "status": "preprocess_status"}
        )
        series_df = pl.concat(
            [
                pl.read_json(f"{d}/{f}/series.json").drop(
                    "currents_by_instance",
                )
                for f in meta.series
            ]
        )
        results_df = pl.concat(
            [
                pl.read_json(f"{d}/{f}/segmentation_result.json").rename(
                    {
                        "status": "segment_status",
                        "vertebrae_centroid": "vertebrae_centroid_xyz",
                        "ct_pixel_spacing": "ct_pixel_spacing_xyz",
                    }
                )
                for f in meta.series
            ]
        )
        frames.append(
            study_df.join(series_df, on="series_name").join(
                results_df, on="series_name"
            )
        )

    combined = pl.concat(frames)
    combined = unnest_and_normalize_dataframe(combined)

    filepath = (
        Path(args.output_file)
        if args.output_file
        else args.results_dir.parent.joinpath("clinical_segmentation_results.csv")
    )

    if filepath.suffix == ".csv":
        if args.sheet_per_contrast:
            log.warning(
                "Writing to `.csv` format does not support argument `--sheet-per-contrast`"
            )
        combined.write_csv(filepath, include_header=True, separator=";")
    elif filepath.suffix in [".xlsx", ".xls"]:
        with Workbook(filepath) as wb:
            if args.sheet_per_contrast:
                for contrast in combined["contrast_phase"].unique().sort().to_list():
                    combined.filter(pl.col("contrast_phase") == contrast).write_excel(
                        workbook=wb, worksheet=contrast
                    )
            else:
                combined.write_excel(workbook=wb)

    log.info(
        f"Collected {len(combined)} results across {len(combined['study_uid'].unique())} studies"
    )


def validate_filepath(path_str: str) -> Path:
    filepath = Path(path_str).absolute()
    if not filepath.parent.exists():
        raise argparse.ArgumentTypeError(
            f"Parent directory `{filepath.parent}` not found"
        )

    suffix = filepath.suffix
    supported_suffix = [".csv", ".xlsx", ".xls"]
    if suffix not in supported_suffix:
        raise argparse.ArgumentTypeError(
            f"Unsupported file extension, collect-results supports one of {supported_suffix!r}"
        )
    return filepath


def glob_study_dirs(results_dir: Path, study_cases_path: Path | None) -> Iterable[Path]:
    dirpaths = results_dir.glob("PAT*/")
    if not study_cases_path:
        return dirpaths

    study_cases = read_study_cases_list(study_cases_path)
    missing_cols = [
        col for col in ["participant", "study_uid"] if col not in study_cases
    ]
    if missing_cols:
        raise pl.exceptions.ColumnNotFoundError(
            f"Columns {missing_cols!r} not found in `{study_cases_path}`"
        )
    study_dirnames = (
        study_cases.with_columns(
            concat=pl.concat_str(["participant", "study_uid"], separator="_")
        )
        .get_column("concat")
        .to_list()
    )
    return [d for d in dirpaths if d.name in study_dirnames]


def unnest_and_normalize_dataframe(df: pl.DataFrame) -> pl.DataFrame:

    df = df.with_columns(
        pl.concat_str(
            pl.col("vertebrae_centroid_xyz").struct.field("*"),
            separator=",",
        ).alias("vertebrae_centroid_xyz"),
        pl.col("ct_pixel_spacing_xyz")
        .list.eval(pl.element().round(decimals=4).cast(pl.String))
        .list.join(",")
        .alias("ct_pixel_spacing_xyz"),
    )
    area_cm2 = "area_cm2"
    mean_hu = "mean_hu"
    metric_cols = ["sat", "vat", "imat", "muscle"]
    area_cols = {m: f"{area_cm2}_{m}" for m in metric_cols}
    mean_hu_cols = {m: f"{mean_hu}_{m}" for m in metric_cols}
    metrics_df = (
        df.select(["series_uid", "tissue_metrics"])
        .with_columns(pl.col("tissue_metrics").struct.unnest())
        .with_columns(pl.col(area_cm2).struct.unnest())
        .rename(area_cols)
        .with_columns(pl.col(mean_hu).struct.unnest())
        .rename(mean_hu_cols)
        .drop(["tissue_metrics", "area_cm2", "mean_hu"])
    )

    duration_cols = {
        s: f"duration_{s}" for s in ["spine_s", "tissue_s", "postprocess_s"]
    }
    duration_df = (
        df.select(["series_uid", "durations"])
        .with_columns(pl.col("durations").struct.unnest().round(decimals=4))
        .rename(duration_cols)
        .drop("durations")
    )
    df = (
        df.join(metrics_df, on="series_uid")
        .drop("tissue_metrics")
        .join(duration_df, on="series_uid")
        .drop("durations")
    )
    return df.select(COLUMN_ORDER)


if __name__ == "__main__":
    main()
