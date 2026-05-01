import argparse
import random
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from covariant_scattering.models import UNet, ScatteringUNet, CovariantScatteringUNet
from covariant_scattering.dataset import get_lidc_loaders
from covariant_scattering.config import DEFAULT_DATA_DIR, DEFAULT_OUTPUT_DIR, IMG_SIZE, checkpoint_path

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build_model(model_type: str, j: int = 2):
    if model_type == "scattering":
        return ScatteringUNet(n_channels=1, n_classes=2, img_size=IMG_SIZE, J=j)
    if model_type == "covariant":
        return CovariantScatteringUNet(n_channels=1, n_classes=2, img_size=IMG_SIZE)
    return UNet(n_channels=1, n_classes=2)


def save_predictions_as_imgs(
    loader,
    model,
    folder=DEFAULT_OUTPUT_DIR / "predictions",
    device=DEVICE,
    name="test_predictions.png",
    num_positive=3,
    num_negative=2,
):
    model.eval()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    target_count = num_positive + num_negative
    positive_indices, negative_indices = [], []
    max_check = min(1000, len(loader.dataset))
    check_indices = random.sample(range(len(loader.dataset)), max_check)

    for idx in check_indices:
        _, mask = loader.dataset[idx]
        target = positive_indices if mask.max() > 0 else negative_indices
        target.append(idx)
        if len(positive_indices) >= num_positive and len(negative_indices) >= num_negative:
            break

    indices = positive_indices[:num_positive] + negative_indices[:num_negative]
    is_positive = [True] * min(len(positive_indices), num_positive) + [False] * min(len(negative_indices), num_negative)

    if len(indices) < target_count:
        remaining = target_count - len(indices)
        available = list(set(range(len(loader.dataset))) - set(indices))
        extra_indices = random.sample(available, min(remaining, len(available)))
        indices.extend(extra_indices)
        for idx in extra_indices:
            _, mask = loader.dataset[idx]
            is_positive.append(mask.max() > 0)

    images, targets = zip(*(loader.dataset[idx] for idx in indices))
    images = torch.stack(list(images)).to(device)
    targets = torch.stack(list(targets)).to(device)

    with torch.no_grad():
        probs = torch.softmax(model(images), dim=1)
        preds = torch.argmax(probs, dim=1)

    fig, axes = plt.subplots(target_count, 3, figsize=(12, 4 * target_count))
    if target_count == 1:
        axes = axes.reshape(1, -1)

    for i in range(target_count):
        sample_type = "positive" if is_positive[i] else "negative"
        axes[i, 0].imshow(images[i].cpu().squeeze(0).numpy(), cmap="gray")
        axes[i, 0].set_title(f"CT slice ({sample_type})")
        axes[i, 1].imshow(targets[i].cpu().numpy(), cmap="Reds", vmin=0, vmax=1)
        axes[i, 1].set_title("Ground truth")
        axes[i, 2].imshow(preds[i].cpu().numpy(), cmap="Reds", vmin=0, vmax=1)
        axes[i, 2].set_title("Prediction")
        for ax in axes[i]:
            ax.axis("off")

    save_path = folder / name
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved predictions to {save_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize segmentation predictions")
    parser.add_argument("--model", choices=["unet", "scattering", "covariant"], default="unet")
    parser.add_argument("--J", type=int, default=2, choices=[1, 2], help="Scattering scale")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint path")
    parser.add_argument("--data_dir", default=str(DEFAULT_DATA_DIR), help="Preprocessed LIDC-IDRI directory")
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR / "predictions"), help="Output directory")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_positive", type=int, default=3)
    parser.add_argument("--num_negative", type=int, default=2)
    parser.add_argument("--name", default="test_predictions.png")
    return parser.parse_args()


def main():
    args = parse_args()
    checkpoint = args.checkpoint or str(checkpoint_path(args.model, j=args.J, best=True))
    print(f"Loading {args.model} checkpoint from {checkpoint}")

    model = build_model(args.model, j=args.J).to(DEVICE)
    state = torch.load(checkpoint, map_location=DEVICE)
    model.load_state_dict(state["state_dict"])

    _, _, test_loader = get_lidc_loaders(
        args.data_dir,
        batch_size=args.batch_size,
        img_size=IMG_SIZE,
        num_workers=0,
    )
    save_predictions_as_imgs(
        test_loader,
        model,
        folder=args.output_dir,
        device=DEVICE,
        name=args.name,
        num_positive=args.num_positive,
        num_negative=args.num_negative,
    )


if __name__ == "__main__":
    main()
