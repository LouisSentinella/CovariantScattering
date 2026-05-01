# CovariantScattering

Source code and experiment outputs for a dissertation project on lung nodule segmentation in LIDC-IDRI CT scans. A standard U-Net is compared against scattering-transform U-Net variants, including a full-resolution covariant scattering front end designed to test whether the spatial downsampling in standard scattering limits segmentation performance.

## Repository structure

```text
covariant_scattering/
  models.py             U-Net, ScatteringUNet, and CovariantScatteringUNet definitions
  dataset.py            LIDC-IDRI NumPy dataset and dataloader utilities
  losses.py             Dice and Dice/CrossEntropy losses
  config.py             Shared image size, path defaults, and checkpoint naming helpers

scripts/
  train.py              Training entry point
  evaluate.py           Evaluation: Dice, IoU, HD95, detection metrics, and ROC data
  preprocess_lidc.py    Convert pylidc scans to image/mask NumPy arrays
  visualize.py          Prediction visualisation helper
  visualize_scattering.py Scattering coefficient visualisation helper
  plot_roc.py           ROC comparison plotting helper

outputs/                 Result tables and figures used in the dissertation
checkpoints/             Trained model checkpoints tracked with Git LFS
```

The raw LIDC-IDRI dataset is not included. The committed outputs document the reported experiments, including ROC plots, metric tables, and stratified analysis figures used in the dissertation.

## Environment

Python 3.10 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For GPU training, install a PyTorch build compatible with the local CUDA version if the default pip installation is not suitable. The included Dockerfile provides a CUDA-enabled PyTorch runtime.

## Data layout

Training and evaluation expect preprocessed LIDC-IDRI arrays in this structure:

```text
LIDC-IDRI-preprocessed/
  images/
    train/*.npy
    val/*.npy
    test/*.npy
  masks/
    train/*.npy
    val/*.npy
    test/*.npy
```

Each image file is a single CT slice saved as a NumPy array. Each mask file is a binary segmentation mask with the same filename as its corresponding image.

The default data path is `data/LIDC-IDRI-preprocessed`. It can be overridden with `--data_dir` or the `LIDC_DATA_DIR` environment variable.

## Preprocessing

If the raw LIDC-IDRI scans are available through a configured `pylidc` installation, create the preprocessed arrays with:

```bash
python -m scripts.preprocess_lidc --output_dir /path/to/LIDC-IDRI-preprocessed
```

## Training

```bash
# Standard U-Net
python -m scripts.train --model unet --data_dir /path/to/LIDC-IDRI-preprocessed --checkpoint_name checkpoints/unet_checkpoint.pth.tar

# Scattering U-Net, J=1
python -m scripts.train --model scattering --J 1 --data_dir /path/to/LIDC-IDRI-preprocessed --checkpoint_name checkpoints/j1_scattering_checkpoint.pth.tar

# Scattering U-Net, J=2
python -m scripts.train --model scattering --J 2 --data_dir /path/to/LIDC-IDRI-preprocessed --checkpoint_name checkpoints/j2_scattering_checkpoint.pth.tar

# Covariant scattering U-Net
python -m scripts.train --model covariant --data_dir /path/to/LIDC-IDRI-preprocessed --checkpoint_name checkpoints/covariant_checkpoint.pth.tar
```

Notable options: `--epochs`, `--batch_size`, `--lr`, `--patience`, `--dropout`, `--weight_decay`, `--subset`, `--num_workers`, `--seed`.

## Evaluation

```bash
python -m scripts.evaluate \
  --model covariant \
  --checkpoint checkpoints/covariant_checkpoint_best.pth.tar \
  --data_dir /path/to/LIDC-IDRI-preprocessed \
  --output_dir outputs/results/covariant
```

For `ScatteringUNet`, specify the scattering scale used during training:

```bash
python -m scripts.evaluate \
  --model scattering \
  --J 1 \
  --checkpoint checkpoints/j1_scattering_checkpoint_best.pth.tar \
  --data_dir /path/to/LIDC-IDRI-preprocessed \
  --output_dir outputs/results/scattering_j1
```

## Included results

`outputs/` contains the result CSV/JSON/PNG artifacts used in the dissertation: full-data and subset runs, ROC comparisons, architecture/visualisation figures, and stratified result tables. Raw CT data is excluded — LIDC-IDRI must be obtained separately through the official dataset route.

Representative full-dataset test metrics from the included outputs:

| Model                  | Mean Dice | Median Dice | Mean IoU | Sensitivity | Specificity | Precision |
|----------------------|----------:|------------:|---------:|------------:|------------:|----------:|
| U-Net                |     0.385 |       0.222 |    0.325 |       0.570 |       0.937 |     0.351 |
| ScatteringUNet J=1   |     0.385 |       0.276 |    0.322 |       0.578 |       0.953 |     0.421 |
| ScatteringUNet J=2   |     0.351 |       0.073 |    0.288 |       0.568 |       0.936 |     0.343 |
| CovariantScatteringUNet | 0.395 |   0.308 |    0.333 |       0.591 |       0.941 |     0.373 |

## Checkpoints

Trained checkpoints are provided through Git LFS:

```text
checkpoints/unet_checkpoint_best.pth.tar
checkpoints/j1_scattering_checkpoint_best.pth.tar
checkpoints/j2_scattering_checkpoint_best.pth.tar
checkpoints/covariant_checkpoint_best.pth.tar
checkpoints/01_unet_checkpoint_best.pth.tar
checkpoints/j1_01_scattering_checkpoint_best.pth.tar
checkpoints/j2_01_scattering_checkpoint_best.pth.tar
checkpoints/01_covariant_checkpoint_best.pth.tar
```

The `01_` prefix indicates subset/0.1-data experiments; the remaining are full-data experiments.

## Reproducibility notes

- Random seeds are exposed through `--seed` in `scripts/train.py`.
- Training uses class balancing for the train split by default.
- Validation and test evaluation use the natural distribution unless `--balance` is passed.
- Full reproduction requires the same preprocessing procedure, data split, and checkpoint files used during the experiments.