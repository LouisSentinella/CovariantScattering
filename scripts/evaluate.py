"""
Evaluation script for UNet and ScatteringUNet models.
Computes Dice, IoU, and Hausdorff distance on test set.
"""

import torch
import numpy as np
from pathlib import Path
from scipy.ndimage import distance_transform_edt
from typing import Dict, List, Tuple
import json
import csv
import argparse
from datetime import datetime

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from covariant_scattering.models import UNet, ScatteringUNet, CovariantScatteringUNet
from covariant_scattering.dataset import get_lidc_loaders
from covariant_scattering.config import DEFAULT_DATA_DIR, DEFAULT_OUTPUT_DIR, IMG_SIZE, checkpoint_path


class SegmentationMetrics:
    """Compute segmentation metrics: Dice, IoU, Hausdorff."""

    def __init__(self, smooth: float = 1e-6):
        self.smooth = smooth

    def dice_coefficient(self, pred: np.ndarray, target: np.ndarray) -> float:
        """Compute Dice coefficient (F1 score for segmentation)."""
        intersection = np.sum(pred * target)
        return (2.0 * intersection + self.smooth) / (np.sum(pred) + np.sum(target) + self.smooth)

    def iou(self, pred: np.ndarray, target: np.ndarray) -> float:
        """Compute Intersection over Union (Jaccard index)."""
        intersection = np.sum(pred * target)
        union = np.sum(pred) + np.sum(target) - intersection
        return (intersection + self.smooth) / (union + self.smooth)

    def hausdorff_distance(self, pred: np.ndarray, target: np.ndarray, percentile: float = 95) -> float:
        """
        Compute Hausdorff distance (95th percentile by default).
        Returns inf if either mask is empty.
        """
        if np.sum(pred) == 0 and np.sum(target) == 0:
            return 0.0
        if np.sum(pred) == 0 or np.sum(target) == 0:
            return float('inf')

        # Compute distance transforms
        pred_boundary = self._get_boundary_distances(pred, target)
        target_boundary = self._get_boundary_distances(target, pred)

        # Combine distances
        all_distances = np.concatenate([pred_boundary, target_boundary])

        if len(all_distances) == 0:
            return 0.0

        return np.percentile(all_distances, percentile)

    def _get_boundary_distances(self, mask1: np.ndarray, mask2: np.ndarray) -> np.ndarray:
        """Get distances from boundary of mask1 to nearest point in mask2."""
        # Distance transform of inverted mask2 gives distance to nearest mask2 point
        dist_to_mask2 = distance_transform_edt(~mask2.astype(bool))

        # Get boundary of mask1
        boundary = self._get_boundary(mask1)

        # Return distances at boundary points
        return dist_to_mask2[boundary]

    def _get_boundary(self, mask: np.ndarray) -> np.ndarray:
        """Extract boundary pixels of a binary mask."""
        from scipy.ndimage import binary_erosion
        eroded = binary_erosion(mask.astype(bool))
        boundary = mask.astype(bool) & ~eroded
        return boundary

    def compute_all(self, pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
        """Compute all metrics for a single prediction-target pair."""
        return {
            'dice': self.dice_coefficient(pred, target),
            'iou': self.iou(pred, target),
            'hausdorff_95': self.hausdorff_distance(pred, target, percentile=95),
        }


def load_model(checkpoint_path: str, model_type: str, device: str, img_size: Tuple[int, int] = (256, 256), J: int = 2):
    """Load a trained model from checkpoint."""
    if model_type == 'scattering':
        model = ScatteringUNet(n_channels=1, n_classes=2, img_size=img_size, J=J)
    elif model_type == 'covariant':
        model = CovariantScatteringUNet(n_channels=1, n_classes=2, img_size=img_size)
    else:
        model = UNet(n_channels=1, n_classes=2)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['state_dict'])
    model = model.to(device)
    model.eval()

    return model


def evaluate(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: str,
    verbose: bool = True
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    """
    Evaluate model on a dataloader.

    Returns:
        aggregate_metrics: Mean metrics across all samples
        per_sample_metrics: List of metrics for each sample
                            (includes max_prob_nodule for ROC curves)
    """
    metrics_calculator = SegmentationMetrics()
    per_sample_metrics = []

    model.eval()
    with torch.no_grad():
        for batch_idx, (images, targets) in enumerate(dataloader):
            images = images.to(device)
            targets_np = targets.cpu().numpy()

            # Forward pass
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)        # (B, 2, H, W)
            preds = outputs.argmax(dim=1).cpu().numpy()
            # Per-sample detection score: max P(nodule) across all pixels
            max_prob = probs[:, 1].amax(dim=(-2, -1)).cpu().numpy()  # (B,)

            # Compute metrics for each sample in batch
            for i in range(preds.shape[0]):
                pred = preds[i]
                target = targets_np[i]

                sample_metrics = metrics_calculator.compute_all(pred, target)
                sample_metrics['has_nodule'] = bool(target.max() > 0)
                sample_metrics['predicted_nodule'] = bool(pred.max() > 0)
                sample_metrics['max_prob_nodule'] = float(max_prob[i])
                per_sample_metrics.append(sample_metrics)

            if verbose and (batch_idx + 1) % 10 == 0:
                print(f"  Processed {batch_idx + 1}/{len(dataloader)} batches")

    # Aggregate metrics
    aggregate_metrics = aggregate_results(per_sample_metrics)

    return aggregate_metrics, per_sample_metrics


def aggregate_results(per_sample_metrics: List[Dict[str, float]]) -> Dict[str, float]:
    """Compute aggregate statistics from per-sample metrics."""
    if not per_sample_metrics:
        return {}

    # Separate positive samples (with nodules) for meaningful metrics
    positive_samples = [m for m in per_sample_metrics if m['has_nodule']]
    all_samples = per_sample_metrics

    # Filter out inf values for Hausdorff
    valid_hausdorff = [m['hausdorff_95'] for m in positive_samples if m['hausdorff_95'] != float('inf')]

    results = {
        # Overall metrics
        'num_samples': len(all_samples),
        'num_positive': len(positive_samples),
        'num_negative': len(all_samples) - len(positive_samples),

        # Dice (on positive samples only - more meaningful)
        'dice_mean': np.mean([m['dice'] for m in positive_samples]) if positive_samples else 0.0,
        'dice_std': np.std([m['dice'] for m in positive_samples]) if positive_samples else 0.0,
        'dice_median': np.median([m['dice'] for m in positive_samples]) if positive_samples else 0.0,

        # IoU (on positive samples only)
        'iou_mean': np.mean([m['iou'] for m in positive_samples]) if positive_samples else 0.0,
        'iou_std': np.std([m['iou'] for m in positive_samples]) if positive_samples else 0.0,
        'iou_median': np.median([m['iou'] for m in positive_samples]) if positive_samples else 0.0,

        # Hausdorff (on positive samples with valid distance)
        'hausdorff_95_mean': np.mean(valid_hausdorff) if valid_hausdorff else float('inf'),
        'hausdorff_95_std': np.std(valid_hausdorff) if valid_hausdorff else 0.0,
        'hausdorff_95_median': np.median(valid_hausdorff) if valid_hausdorff else float('inf'),

        # Detection metrics
        'true_positives': sum(1 for m in all_samples if m['has_nodule'] and m['predicted_nodule']),
        'false_positives': sum(1 for m in all_samples if not m['has_nodule'] and m['predicted_nodule']),
        'true_negatives': sum(1 for m in all_samples if not m['has_nodule'] and not m['predicted_nodule']),
        'false_negatives': sum(1 for m in all_samples if m['has_nodule'] and not m['predicted_nodule']),
    }

    # Compute detection accuracy
    tp, fp, tn, fn = results['true_positives'], results['false_positives'], results['true_negatives'], results['false_negatives']
    results['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # Recall
    results['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    results['precision'] = tp / (tp + fp) if (tp + fp) > 0 else 0.0

    return results


def save_results(
    aggregate_metrics: Dict[str, float],
    per_sample_metrics: List[Dict[str, float]],
    output_dir: str,
    model_name: str
):
    """Save evaluation results to JSON and CSV."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save aggregate metrics as JSON
    aggregate_file = output_path / f"{model_name}_metrics_{timestamp}.json"
    with open(aggregate_file, 'w') as f:
        json.dump(aggregate_metrics, f, indent=2)
    print(f"Saved aggregate metrics to {aggregate_file}")

    # Save per-sample metrics as CSV
    csv_file = output_path / f"{model_name}_per_sample_{timestamp}.csv"
    with open(csv_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=per_sample_metrics[0].keys())
        writer.writeheader()
        writer.writerows(per_sample_metrics)
    print(f"Saved per-sample metrics to {csv_file}")

    return aggregate_file, csv_file


def compute_roc(
    per_sample_metrics: List[Dict[str, float]]
) -> Tuple[List[float], List[float], float]:
    """Compute detection-level ROC curve.

    Score per sample = max predicted P(nodule) across all pixels.
    Label = 1 if the slice contains a nodule, 0 otherwise.
    """
    scores = [m['max_prob_nodule'] for m in per_sample_metrics]
    labels = [int(m['has_nodule']) for m in per_sample_metrics]

    try:
        from sklearn.metrics import roc_curve, auc as sklearn_auc
        fpr, tpr, _ = roc_curve(labels, scores)
        return fpr.tolist(), tpr.tolist(), float(sklearn_auc(fpr, tpr))
    except ImportError:
        pass

    # Manual fallback (no sklearn)
    labels_arr = np.array(labels)
    scores_arr = np.array(scores)
    n_pos = int(labels_arr.sum())
    n_neg = len(labels_arr) - n_pos
    thresholds = np.linspace(1.0, 0.0, 500)
    fpr_list, tpr_list = [], []
    for t in thresholds:
        pred = (scores_arr >= t).astype(int)
        tp = int(((pred == 1) & (labels_arr == 1)).sum())
        fp = int(((pred == 1) & (labels_arr == 0)).sum())
        tpr_list.append(tp / n_pos if n_pos > 0 else 0.0)
        fpr_list.append(fp / n_neg if n_neg > 0 else 0.0)
    fpr_arr = np.array(fpr_list)
    tpr_arr = np.array(tpr_list)
    roc_auc = float(np.trapz(tpr_arr[::-1], fpr_arr[::-1]))
    return fpr_arr.tolist(), tpr_arr.tolist(), roc_auc


def save_roc(
    per_sample_metrics: List[Dict[str, float]],
    output_dir: str,
    model_name: str,
) -> float:
    """Compute ROC, save JSON data and individual PNG plot. Returns AUC."""
    fpr, tpr, roc_auc = compute_roc(per_sample_metrics)

    output_path = Path(output_dir)
    roc_file = output_path / f"{model_name}_roc.json"
    with open(roc_file, 'w') as f:
        json.dump({'model': model_name, 'auc': roc_auc, 'fpr': fpr, 'tpr': tpr}, f)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, lw=2, label=f'AUC = {roc_auc:.3f}')
    ax.plot([0, 1], [0, 1], 'k--', lw=1)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(f'ROC — {model_name}')
    ax.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(output_path / f"{model_name}_roc.png", dpi=150)
    plt.close()

    print(f"  ROC AUC: {roc_auc:.4f}  (saved to {roc_file.name})")
    return roc_auc


def print_results(metrics: Dict[str, float], model_name: str):
    """Pretty print evaluation results."""
    print("\n" + "="*60)
    print(f"EVALUATION RESULTS: {model_name}")
    print("="*60)

    print(f"\nDataset: {metrics['num_samples']} samples "
          f"({metrics['num_positive']} positive, {metrics['num_negative']} negative)")

    print("\n--- Segmentation Metrics (positive samples only) ---")
    print(f"Dice Coefficient:  {metrics['dice_mean']:.4f} ± {metrics['dice_std']:.4f} (median: {metrics['dice_median']:.4f})")
    print(f"IoU (Jaccard):     {metrics['iou_mean']:.4f} ± {metrics['iou_std']:.4f} (median: {metrics['iou_median']:.4f})")

    h95_mean = metrics['hausdorff_95_mean']
    h95_str = f"{h95_mean:.2f}" if h95_mean != float('inf') else "inf"
    print(f"Hausdorff 95:      {h95_str} ± {metrics['hausdorff_95_std']:.2f} pixels")

    print("\n--- Detection Metrics ---")
    print(f"Sensitivity (Recall): {metrics['sensitivity']:.4f}")
    print(f"Specificity:          {metrics['specificity']:.4f}")
    print(f"Precision:            {metrics['precision']:.4f}")
    print(f"TP: {metrics['true_positives']}, FP: {metrics['false_positives']}, "
          f"TN: {metrics['true_negatives']}, FN: {metrics['false_negatives']}")

    print("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(description='Evaluate segmentation model')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model checkpoint (default: checkpoints/{model}_checkpoint_best.pth.tar)')
    parser.add_argument('--model', type=str, choices=['unet', 'scattering', 'covariant'], default='scattering',
                        help='Model type')
    parser.add_argument('--data_dir', type=str, default=str(DEFAULT_DATA_DIR),
                        help='Path to preprocessed LIDC-IDRI data')
    parser.add_argument('--output_dir', type=str, default=str(DEFAULT_OUTPUT_DIR / 'results'),
                        help='Directory to save results')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size for evaluation')
    parser.add_argument('--split', type=str, choices=['val', 'test'], default='test',
                        help='Dataset split to evaluate on')
    parser.add_argument('--balance', action='store_true', default=False,
                        help='Balance the evaluation set (to test distribution shift hypothesis)')
    parser.add_argument('--J', type=int, default=2, choices=[1, 2],
                        help='Scattering scale (only used for --model scattering, default: 2)')
    args = parser.parse_args()
    if args.checkpoint is None:
        args.checkpoint = str(checkpoint_path(args.model, j=args.J, best=True))

    IMG_SIZE_LOCAL = IMG_SIZE

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load model
    print(f"Loading {args.model} model from {args.checkpoint}...")
    model = load_model(args.checkpoint, args.model, device, IMG_SIZE_LOCAL, J=args.J)

    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params:,} total, {trainable_params:,} trainable")

    # Load data
    print(f"Loading {args.split} data from {args.data_dir}...")
    balance_val = args.balance and args.split == 'val'
    balance_test = args.balance and args.split == 'test'
    _, val_loader, test_loader = get_lidc_loaders(
        args.data_dir,
        batch_size=args.batch_size,
        img_size=IMG_SIZE_LOCAL,
        num_workers=0,
        balance_val=balance_val,
        balance_test=balance_test,
    )
    dataloader = test_loader if args.split == 'test' else val_loader
    print(f"Loaded {len(dataloader)} batches")

    # Evaluate
    print(f"\nEvaluating on {args.split} set...")
    aggregate_metrics, per_sample_metrics = evaluate(model, dataloader, device)

    # Add model info to metrics
    aggregate_metrics['model_type'] = args.model
    aggregate_metrics['checkpoint'] = args.checkpoint
    aggregate_metrics['num_params'] = num_params
    aggregate_metrics['trainable_params'] = trainable_params

    # Print results
    model_name = f"{args.model}_unet"
    print_results(aggregate_metrics, model_name)

    # Save results
    save_results(aggregate_metrics, per_sample_metrics, args.output_dir, model_name)
    save_roc(per_sample_metrics, args.output_dir, model_name)

    return aggregate_metrics


if __name__ == '__main__':
    main()
