from pathlib import Path

from loguru import logger as log

from sarcosegv2._types import StrPath
from sarcosegv2.data_io import read_from_json

NNUNET_JSON_FILES = ("dataset.json", "plans.json", "predict_from_raw_data_args.json")


def find_dicoms(dicom_dir: Path) -> tuple[list[Path], Path] | None:
    """
    Discover DICOM files excluding DICOMDIR file.

    Parameters
    ----------
    dicom_dir : Path
        Path to DICOM study directory.

    Returns
    -------
    paths : list(Path)
        List of discovered DICOM file paths, otherwise `None`.
    root : Path
        Root path of study directory.
    """

    for root, dirs, files in dicom_dir.walk():
        if len(files) == 0 or "DICOMDIR" in files:
            continue
        paths = [f for f in root.iterdir() if f.is_file()]

        if not paths:
            return None
        return paths, root


def read_tube_currents(filepath: StrPath) -> dict[str, float] | None:
    return read_from_json(filepath).get("currents_by_instance")


def remove_nnunet_jsons(dirpath: StrPath):
    dirpath = Path(dirpath)
    [
        file.unlink()
        for filename in NNUNET_JSON_FILES
        for file in dirpath.rglob(filename)
    ]
    log.info(f"Removed {NNUNET_JSON_FILES} files from `{dirpath}`")
