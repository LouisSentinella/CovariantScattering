import argparse
from pathlib import Path

import numpy as np
import pylidc as pl
from pylidc.utils import consensus
from tqdm import tqdm

from covariant_scattering.config import DEFAULT_DATA_DIR


def preprocess_with_pylidc(output_dir: str, train_split: float = 0.7, val_split: float = 0.15):
    output_path = Path(output_dir)

    for split in ["train", "val", "test"]:
        (output_path / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_path / "masks" / split).mkdir(parents=True, exist_ok=True)

    print("Querying LIDC database...")
    scans = pl.query(pl.Scan).all()
    print(f"Found {len(scans)} scans")

    np.random.seed(42)
    indices = np.random.permutation(len(scans))

    train_end = int(train_split * len(scans))
    val_end = train_end + int(val_split * len(scans))

    train_indices = set(indices[:train_end])
    val_indices = set(indices[train_end:val_end])

    slice_count = {"train": 0, "val": 0, "test": 0}

    for scan_idx, scan in enumerate(tqdm(scans, desc="Processing scans")):
        try:
            if scan_idx in train_indices:
                split = "train"
            elif scan_idx in val_indices:
                split = "val"
            else:
                split = "test"

            vol = scan.to_volume()
            nodules = scan.cluster_annotations()

            for slice_idx in range(vol.shape[2]):
                ct_slice = vol[:, :, slice_idx]
                mask = np.zeros_like(ct_slice, dtype=np.uint8)

                for nodule_cluster in nodules:
                    cmask, cbbox, _ = consensus(nodule_cluster, clevel=0.5)

                    if cbbox[2].start <= slice_idx <= cbbox[2].stop:
                        z_idx = slice_idx - cbbox[2].start
                        if z_idx < cmask.shape[2]:
                            nodule_slice = cmask[:, :, z_idx]
                            y_start, y_end = cbbox[0].start, cbbox[0].stop
                            x_start, x_end = cbbox[1].start, cbbox[1].stop

                            mask[y_start:y_end, x_start:x_end] = np.maximum(
                                mask[y_start:y_end, x_start:x_end],
                                nodule_slice,
                            )

                scan_id = scan.patient_id
                filename = f"{scan_id}_slice_{slice_idx:03d}.npy"

                np.save(output_path / "images" / split / filename, ct_slice.astype(np.float32))
                np.save(output_path / "masks" / split / filename, mask.astype(np.uint8))
                slice_count[split] += 1

        except Exception as exc:
            print(f"Error processing scan {scan_idx}: {exc}")
            continue

    print("\nPreprocessing complete!")
    print(f"Train slices: {slice_count['train']}")
    print(f"Val slices: {slice_count['val']}")
    print(f"Test slices: {slice_count['test']}")
    print(f"Total slices: {sum(slice_count.values())}")


def main():
    parser = argparse.ArgumentParser(description="Preprocess LIDC-IDRI dataset")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(DEFAULT_DATA_DIR),
        help="Output directory for preprocessed data",
    )
    parser.add_argument(
        "--train_split",
        type=float,
        default=0.7,
        help="Fraction of data for training",
    )
    parser.add_argument(
        "--val_split",
        type=float,
        default=0.15,
        help="Fraction of data for validation",
    )

    args = parser.parse_args()
    preprocess_with_pylidc(args.output_dir, args.train_split, args.val_split)


if __name__ == "__main__":
    main()
