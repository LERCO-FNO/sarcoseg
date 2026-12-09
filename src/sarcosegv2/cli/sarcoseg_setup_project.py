import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

from huggingface_hub import snapshot_download
from loguru import logger as log
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from totalsegmentator.config import get_weights_dir
from totalsegmentator.libs import download_pretrained_weights

from sarcosegv2.data_io import write_to_toml
from sarcosegv2.pacs import PacsAccessor

TOTALSEG_TASK_IDS = {
    "vertebrae_body": 305,
    "vertebrae_pp_refined": 803,
}


def download_models():
    download_spine_model()
    download_tissue_model()


def download_tissue_model():
    """
    Helper script for downloading tissue segmentation model.
    """
    repo = "git@github.com:mazurowski-lab/CT-Muscle-and-Fat-Segmentation.git"
    branch = "main"
    folder = "nnUNetTrainer__nnUNetResEncUNetXLPlans__2d"
    nnunet_results_dir = Path.home().joinpath(".nnunet/nnUNet_results")
    model_dest = nnunet_results_dir.joinpath("mazurowski_tissue_4_types")

    nnunet_results_dir.mkdir(exist_ok=True, parents=True)
    if not model_dest.exists():
        log.info(
            f"Downloading mazurowski-tissue-4-types model weights to `{model_dest}`"
        )
        # A terrible model download due to the source having model fingerprint on github repo
        # and model weights on huggingface
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--depth",
                    "1",
                    "--filter=blob:none",
                    "--sparse",
                    "--branch",
                    branch,
                    repo,
                    tmp,
                ],
                check=True,
            )
            subprocess.run(
                ["git", "sparse-checkout", "set", folder],
                cwd=tmp,
                check=True,
            )
            shutil.copytree(
                Path(tmp) / folder,
                model_dest,
                dirs_exist_ok=True,
            )
            model_fold = model_dest / "fold_5"
            snapshot_download(
                "Yaqian1998/CT-Muscle-and-Fat-Segmentation", local_dir=model_fold
            )

    predictor = nnUNetPredictor()
    predictor.initialize_from_trained_model_folder(str(model_dest), use_folds=(5,))
    if predictor.dataset_json:
        log.info(f"Model dataset: {predictor.dataset_json!r}")
    else:
        raise ValueError(
            f"Error while testing model initialization, verify correct model files placement in `{model_dest}` as per nnUNetv2 specification"
        )


def download_spine_model():
    """
    Helper script for downloading spine segmentation model.

    For simplicity sake use default TotalSegmentator directory for downloaded models:
    - Linux: ~/.totalsegmentator
    - Windows: drive:/Users/<username>/.totalsegmentator (windows)
    """

    # ----- TotalSegmentator models -----
    totalseg_dir = Path().home().joinpath(".totalsegmentator")
    totalseg_dir.mkdir(exist_ok=True)
    weights_dir = get_weights_dir()
    for task, id in TOTALSEG_TASK_IDS.items():
        dataset = list(weights_dir.glob(f"Dataset{id}*/"))
        if dataset:
            log.info(f"Task {task} (id {id}) exists at `{dataset[0]}`")
        else:
            log.info(f"Downloading task {task} (id {id})")
            download_pretrained_weights(id)


def create_config_file():
    """
    Helper script for creating a configuration file for sarcosegv2.pacs.PacsAccessor instatiation.
    Modify configuration file by hand if needed.
    """

    parser = argparse.ArgumentParser(
        "sarcoseg-create-config", description="Create PACS configuration file"
    )
    parser.add_argument(
        "-pi", "--pacs-ip", type=str, help="PACS IP address", default="<IP>"
    )
    parser.add_argument(
        "-pp", "--pacs-port", type=int, help="PACS port number", default=-1
    )
    parser.add_argument(
        "-aet", "--calling-ae", type=str, help="AE title of caller", default="<AE>"
    )
    parser.add_argument(
        "-aec", "--called-ae", type=str, help="AE title of called PACS", default="<AE>"
    )
    parser.add_argument(
        "-si",
        "--store-ip",
        type=str,
        help="IP address of storage machine",
        default="<IP>",
    )
    parser.add_argument(
        "-sp",
        "--store-port",
        type=int,
        help="Port number of storage machine",
        default=-1,
    )
    parser.add_argument(
        "-dd",
        "--download-directory",
        type=str,
        help="Directory path for DICOM file storage",
        default="./input_data",
    )
    args = parser.parse_args()

    pairs = {k: v for k, v in args.__dict__.items()}
    none_vals = [k for k, v in pairs.items() if not v]
    if none_vals:
        log.warning(
            f"These key-value pairs have no value {none_vals!r}, set them manually!"
        )
    config = {
        "pacs": {
            "ip": pairs.get("pacs_ip"),
            "port": pairs.get("pacs_port"),
            "calling_ae": pairs.get("calling_ae"),
            "called_ae": pairs.get("called_ae"),
            "local_ip": pairs.get("store_ip"),
            "store_port": pairs.get("store_port"),
            "download_directory": pairs.get("download_directory"),
        }
    }
    fp = Path.cwd().absolute().joinpath("config.toml")
    write_to_toml(fp, config)
    PacsAccessor.from_config(fp)  # test an instatiation
    log.info(f"Written PACS configuration to `{fp}`")
