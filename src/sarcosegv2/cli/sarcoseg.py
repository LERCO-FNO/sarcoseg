import argparse
import sys
from pathlib import Path

from loguru import logger as log

from sarcosegv2.data_io import read_study_cases_list
from sarcosegv2.data_models import StudyMetadata
from sarcosegv2.pacs import PacsAccessor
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
        # dest="study_case_file",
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


def validate_study_cases_file(path_str: str) -> Path:
    path = Path(path_str.lower())
    if not path.exists():
        raise argparse.ArgumentTypeError(f"File not found at `{path}`")

    if path.suffix not in {".csv", ".json"}:
        raise argparse.ArgumentTypeError(
            f"Unsupported file extension `{path.name}`, expected *.csv or *.json"
        )
    return path


def main():
    args = get_args()

    print(args)

    if not args.verbose:
        log.remove()
        log.add(sys.stderr, level="INFO")

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    df = read_study_cases_list(args.study_cases_file)
    study_cases = [StudyMetadata.from_mapping(d) for d in df.to_dicts()]

    log.info(
        f"Requested {len(study_cases)} study cases for preprocessing and segmentation"
    )

    pacs_acc = PacsAccessor.from_config("./dev/dev_config.toml")

    for case in study_cases:
        log.info("\n" + ("-" * 50) + "\n")
        study_dir = Path(args.input_dir, f"{case.study_uid}")
        print(f"{list(study_dir.rglob('*'))=}")
        if not study_dir.exists() or len(list(study_dir.rglob("*"))) == 0:
            log.info(
                f"Input study directory `{study_dir}` not found, trying to download from PACS..."
            )

            # found_series = pacs_acc.find_series(case.study_uid)
            # if found_series is None:
            #     continue
            # pacs_acc.move_series({case.study_uid: found_series})


    if args.remove_nnunet_json:
        remove_nnunet_jsons(output_dir)


if __name__ == "__main__":
    main()
