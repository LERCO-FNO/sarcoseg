import argparse
from glob import glob
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import polars as pl
from xlsxwriter import Workbook

from sarcosegv2._types import StrPath
from sarcosegv2.data_io import read_from_json
from sarcosegv2.data_models import StudyMetadata

DEFAULT_EXCLUDED_FILES = (
    "dataset.json",
    "plans.json",
    "predict_from_raw_data_args.json",
    "inst_num_currents.json",
)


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
        "--sheet-by-contrast",
        action="store_true",
        help="Separate results into sheets per contrast phase",
    )

    # parser.add_argument("-i", "--input-dir", type=Path, help="Path to input directory")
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
    study_file = results_dir.rglob("study.json")

    frames = []
    for file in study_file:
        meta = StudyMetadata.from_mapping(read_from_json(file))
        study_df = pl.DataFrame(meta.to_mapping()).rename({"series": "series_name"})
        series_df = pl.concat(
            [
                pl.read_json(f"{file.parent}/{f}/series.json").drop(
                    "currents_by_instance",
                )
                for f in meta.series
            ]
        )
        frames.append(study_df.join(series_df, on="series_name"))

    combined = pl.concat(frames)
    print(combined.head())

    wbfile = Path.cwd().joinpath("clinical_segmentation_results.xlsx")
    with Workbook(wbfile) as wb:
        for contrast in combined["contrast_phase"].unique().to_list():
            combined.filter(pl.col("contrast_phase") == contrast).write_excel(
                workbook=wb, worksheet=contrast
            )


if __name__ == "__main__":
    main()
