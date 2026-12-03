import argparse
from pathlib import Path

from loguru import logger as log
from totalsegmentator.config import setup_totalseg
from totalsegmentator.libs import download_pretrained_weights

from sarcosegv2.data_io import write_to_toml
from sarcosegv2.pacs import PacsAccessor

MODELS = {
    "totalsegmentator-spine": {"url": "", "dest_folder": ""},
    "mazurowski-tissue-4-types": {
        "url": "https://drive.google.com/uc?export=download&id=1ssy-q1wCqaox4bUwX7xUFOX443saugIX",
        "dest_folder": "mazurowski_tissue_4_types",
    },
}


def get_args():
    parser = argparse.ArgumentParser()

    subparsers = parser.add_subparsers()
    dp = subparsers.add_parser("download-models", help="Download segmentation models")
    dp.add_argument(
        "--spine-model",
        default="totalsegmentator-spine",
        help="Select spine model to download",
        choices=["totalsegmentator-spine"],
    )
    dp.add_argument(
        "--tissue-model",
        default="mazurowski-tissue-4-types",
        help="Select tissue model to download",
        choices=["mazurowski-tissue-4-types"],
    )

    cp = subparsers.add_parser("create-config", help="Create PACS configuration file")
    cp.set_defaults(func=create_config_file)
    cp.add_argument("--pacs-ip", type=str, help="PACS IP address")
    cp.add_argument("--pacs-port", type=int, help="PACS port number")
    cp.add_argument("--calling-aet", type=str, help="AE title of caller")
    cp.add_argument("--called-aet", type=str, help="AE title of called PACS")
    cp.add_argument("--store-ip", type=str, help="IP address of storage machine")
    cp.add_argument("--store-port", type=int, help="Port number of storage machine")
    cp.add_argument(
        "--download-dir", type=str, help="Directory path for DICOM file storage"
    )

    return parser.parse_args()


def main():
    args = get_args()
    args.func(args)


def download_models():
    models_dir = Path.cwd().absolute().joinpath("models")


def donwload_mazurowski_tissue():
    log.info("Downloading mazurowski tissue 4 types weights")
    url = MODELS["mazurowski-tissue-4-types"]["url"]


def download_totalseg_weight(models_dir: Path):
    setup_totalseg()
    download_pretrained_weights(305)


def create_config_file(args: argparse.Namespace):
    pairs = {k: v for k, v in args.__dict__.items()}
    pairs.pop("func")
    none_vals = [k for k, v in pairs.items() if not v]
    if none_vals:
        log.warning(
            f"These key-value pairs have no value {none_vals!r}, set them manually!"
        )
    print(pairs)
    c = {
        "pacs": {
            "ip": pairs.get("pacs_ip", ""),
            "port": pairs.get("pacs_port", ""),
            "calling_ae": pairs.get("calling_aet", ""),
            "called_ae": pairs.get("called_aet", ""),
            "local_ip": pairs.get("local_ip", ""),
            "store_port": pairs.get("store_port", "ff"),
            "download_directory": pairs.get("download_dir", "ff"),
        }
    }
    print(c)
    fp = Path.cwd().absolute().joinpath("config.toml")
    write_to_toml(fp, c)
    # test_pacs = PacsAccessor.from_config(fp)
    log.info(f"Written PACS configuration to `{fp}`")


if __name__ == "__main__":
    main()
