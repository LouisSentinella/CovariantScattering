from pathlib import Path
import os

IMG_SIZE = (256, 256)
DEFAULT_DATA_DIR = Path(os.environ.get("LIDC_DATA_DIR", "data/LIDC-IDRI-preprocessed"))
DEFAULT_CHECKPOINT_DIR = Path(os.environ.get("UNET_CHECKPOINT_DIR", "checkpoints"))
DEFAULT_OUTPUT_DIR = Path(os.environ.get("UNET_OUTPUT_DIR", "outputs"))


def checkpoint_stem(model: str, j: int = 2, subset: bool = False) -> str:
    prefix = "01_" if subset else ""
    if model == "scattering":
        return f"j{j}_{prefix}scattering_checkpoint"
    return f"{prefix}{model}_checkpoint"


def checkpoint_path(model: str, j: int = 2, best: bool = False, subset: bool = False) -> Path:
    suffix = "_best.pth.tar" if best else ".pth.tar"
    return DEFAULT_CHECKPOINT_DIR / f"{checkpoint_stem(model, j=j, subset=subset)}{suffix}"


def history_path(checkpoint_file: str | Path) -> Path:
    checkpoint_file = Path(checkpoint_file)
    name = checkpoint_file.name.replace(".pth.tar", "_training_history.json")
    return checkpoint_file.with_name(name)


def ensure_parent(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
