import argparse
from datetime import datetime
from pathlib import Path

from loguru import logger as log

from sarcosegv2.cli.sarcoseg import validate_study_cases_file
from sarcosegv2.data_io import read_from_json, read_study_cases_list, write_to_json
from sarcosegv2.data_models import StudyMetadata
from sarcosegv2.segmentation import segment_study
from sarcosegv2.utils import remove_nnunet_jsons


def get_args():
    parser = argparse.ArgumentParser(
        prog="sarcoseg",
        description="A vertebrae and muscle/fat tissue segmentation at mid-body level of L3 vertebrae",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "-i",
        "--input-dir",
        type=Path,
        required=True,
        help="Path to input directory with DICOM files",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default="./output",
        help="Path to output directory",
    )
    parser.add_argument(
        "-s",
        "--study-cases-file",
        type=validate_study_cases_file,
        help="Restrict processing to study cases from this file if study identifiers is found in <input-dir>. Only accepts *.csv and *.json.",
    )
    # parser.add_argument(
    #     "--remove-input-ct-volume",
    #     action="store_true",
    #     default=False,
    #     help="Remove stored `input_volume.nii.gz` files from <output-dir>",
    # )
    # parser.add_argument(
    #     "-z",
    #     "--zip-results",
    #     choices=("output-dir", "study-dir"),
    #     default="separate-dir",
    #     help="Compress results as one archive file or per separate study files",
    # )
    parser.add_argument(
        "--remove-nnunet-json",
        action="store_true",
        default=False,
        help="Remove output nnUNet json files from <output-dir>: dataset.json, plans.json, predict_from_raw_data_args.json",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=False,
        help="Print out at verbose level, including debug information",
    )
    return parser.parse_args()


def main():
    args = get_args()

    ref_study_uids = set(read_study_cases_list(args.study_cases_file)["study_uid"])
    study_cases = [
        StudyMetadata.from_mapping(read_from_json(fp))
        for fp in Path(args.input_dir).rglob("study.json")
    ]

    study_cases = [c for c in study_cases if c.study_uid in ref_study_uids]

    log.info(
        f"Requested {len(study_cases)} study cases for preprocessing and segmentation"
    )
    for study_case in study_cases:
        study_dir = Path(args.input_dir).joinpath(
            f"{study_case.participant}_{study_case.study_uid}"
        )

        seg_result = segment_study(study_dir, study_dir, study_case)
        if seg_result is None:
            log.warning(
                f"Case {study_case.participant} - {study_case.study_uid} cannot find `study.json` at `{study_dir}`"
            )
            continue
        study_case.status = seg_result.status

    dt = datetime.now()
    report = {
        "date": dt.strftime("%Y-%m-%d"),
        "time": dt.strftime("%H:%M:%S"),
        "studies": [s.to_mapping() for s in study_cases],
    }

    filepath = args.output_dir.joinpath(
        f"segment_{dt.strftime('%Y-%m-%d_%H-%M-%S')}.json"
    )
    write_to_json(report, filepath)

    if args.remove_nnunet_json:
        remove_nnunet_jsons(args.output_dir)


if __name__ == "__main__":
    main()
