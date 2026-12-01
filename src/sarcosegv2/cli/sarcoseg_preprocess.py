import argparse
import errno
import os
import sys
from datetime import datetime
from pathlib import Path

from loguru import logger as log

from sarcosegv2.cli.sarcoseg import validate_study_cases_file
from sarcosegv2.data_io import read_study_cases_list, write_to_json
from sarcosegv2.data_models import PreprocessStatus, StudyMetadata
from sarcosegv2.pacs import PacsAccessor
from sarcosegv2.preprocess import preprocess_study


def get_args():
    parser = argparse.ArgumentParser(
        prog="sarcoseg-preprocess",
        description="A DICOM preprocessing pipeline for preparing files for spine/vertebrae segmentation",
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
    parser.add_argument(
        "-p",
        "--pacs-download",
        action="store_true",
        help="Retrieve DICOM study from PACS if not found in <input-dir>",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        help="Path to configuration .toml file, otherwise use file at script execution directory",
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

    if not args.verbose:
        log.remove()
        log.add(sys.stderr, level="INFO")

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    df = read_study_cases_list(args.study_cases_file)
    study_cases = [StudyMetadata.from_mapping(d) for d in df.to_dicts()]

    log.info(f"Requested {len(study_cases)} study cases for preprocessing")

    if not args.config.exists():
        log.error(f"Configuration file {args.config} not found")
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), args.config)

    pacs_acc = PacsAccessor.from_config(args.config)

    for study_case in study_cases:
        log.info("\n" + ("-" * 50) + "\n")
        input_study_dir = input_dir.joinpath(f"{study_case.study_uid}")

        study_case.status = PreprocessStatus.Complete
        if not input_study_dir.exists() or len(list(input_study_dir.rglob("*"))) == 0:
            log.info(f"Input study directory `{input_study_dir}` not found")

            if args.pacs_download:
                log.info(f"Querying {pacs_acc.name} for {study_case.study_uid}...")
                found_series = pacs_acc.find_series(study_case.study_uid)
                if found_series is None:
                    log.warning(
                        f"No series found for study {study_case.participant} - {study_case.study_uid} on {pacs_acc.called_ae}"
                    )
                    study_case.status = PreprocessStatus.PacsStudyNotFound
                    continue

                move_failures = pacs_acc.move_series(
                    {study_case.study_uid: found_series}, args.input_dir
                )
                if len(move_failures) > 0:
                    study_case.status = PreprocessStatus.PacsMoveSeriesFailed
                    continue

        preprocess_study(input_study_dir, output_dir, study_case)
        if len(study_case.series) == 0:
            log.warning(
                f"No valid series for preprocessing/segmentation found for study {study_case.participant} - {study_case.study_uid}"
            )
            study_case.status = PreprocessStatus.PreprocessStudy
            continue

    print(study_cases)
    dt = datetime.now()
    report = {
        "date": dt.date().strftime("%Y-%m-%d"),
        "time": dt.time().strftime("%H:%M:%S"),
        "studies": [s.to_mapping() for s in study_cases],
    }
    filepath = output_dir.joinpath(
        f"preprocess_{dt.strftime('%Y-%m-%d_%H-%M-%S')}.json"
    )
    write_to_json(report, filepath)


if __name__ == "__main__":
    main()
