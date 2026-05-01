import torch
import torch.optim as optim
import json
from torch.utils.data import DataLoader, Subset
from covariant_scattering.models import UNet, ScatteringUNet, CovariantScatteringUNet
from covariant_scattering.dataset import get_lidc_loaders
from covariant_scattering.losses import CombinedLoss
import os
import random
import numpy as np
import argparse

from covariant_scattering.config import DEFAULT_DATA_DIR, DEFAULT_OUTPUT_DIR, checkpoint_path, ensure_parent, history_path, IMG_SIZE

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# Defaults
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
EPOCHS = 50
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_HEIGHT, IMG_WIDTH = IMG_SIZE
DATA_DIR = str(DEFAULT_DATA_DIR)

# Early stopping config
PATIENCE = 10
MIN_DELTA = 0.001


def parse_args():
    parser = argparse.ArgumentParser(description='Train UNet or ScatteringUNet')
    parser.add_argument('--model', type=str, choices=['unet', 'scattering', 'covariant'], default='scattering',
                        help='Model type: unet or scattering (default: scattering)')
    parser.add_argument('--data_dir', type=str, default=DATA_DIR,
                        help='Path to preprocessed LIDC-IDRI data')
    parser.add_argument('--epochs', type=int, default=EPOCHS,
                        help='Max training epochs')
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=LEARNING_RATE,
                        help='Learning rate')
    parser.add_argument('--patience', type=int, default=PATIENCE,
                        help='Early stopping patience')
    parser.add_argument('--checkpoint_name', type=str, default=None,
                        help='Checkpoint filename (default: checkpoints/{model}_checkpoint.pth.tar)')
    parser.add_argument('--prediction_dir', type=str, default=str(DEFAULT_OUTPUT_DIR / 'predictions'),
                        help='Directory for periodic prediction visualisations')
    parser.add_argument('--subset', type=float, default=1.0,
                        help='Fraction of data to use (e.g., 0.1 for 10%%). For quick testing.')
    # Regularization arguments
    parser.add_argument('--augment', action='store_true', default=True,
                        help='Enable data augmentation (default: True)')
    parser.add_argument('--no_augment', dest='augment', action='store_false',
                        help='Disable data augmentation')
    parser.add_argument('--balance_val', action='store_true', default=False,
                        help='Balance validation set to match training distribution')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Weight decay for optimizer (0 to disable)')
    parser.add_argument('--dropout', type=float, default=0.0,
                        help='Dropout rate in decoder (0 to disable)')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='DataLoader workers (default: 4)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility (default: 42)')
    parser.add_argument('--J', type=int, default=2, choices=[1, 2],
                        help='Scattering scale: 1=2x downsample/9ch, 2=4x downsample/81ch (default: 2)')
    return parser.parse_args()


def compute_dice_iou(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6):
    """Returns (dice, iou) — computes shared quantities once to avoid redundant work."""
    pred_binary = (pred == 1).float()
    target_binary = (target == 1).float()

    intersection = (pred_binary * target_binary).sum()
    pred_sum = pred_binary.sum()
    target_sum = target_binary.sum()
    union = pred_sum + target_sum - intersection

    dice = (2.0 * intersection + smooth) / (pred_sum + target_sum + smooth)
    iou = (intersection + smooth) / (union + smooth)
    return dice.item(), iou.item()


def train_fn(loader, model, optimizer, loss_fn, scaler, device):
    model.train()
    total_loss = 0.0
    total_dice = 0.0
    num_batches = 0

    for batch_idx, (data, targets) in enumerate(loader):
        data = data.to(device)
        targets = targets.to(device)

        with torch.amp.autocast(device_type='cuda' if device == 'cuda' else 'cpu'):
            predictions = model(data)
            loss = loss_fn(predictions, targets)

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        pred_classes = torch.argmax(predictions, dim=1)
        batch_dice, _ = compute_dice_iou(pred_classes, targets)
        total_dice += batch_dice
        num_batches += 1

        if batch_idx % 20 == 0:
            print(f"  Batch {batch_idx}/{len(loader)} - Loss: {loss.item():.4f}")

    avg_loss = total_loss / num_batches
    avg_dice = total_dice / num_batches
    return avg_loss, avg_dice


def validate_fn(loader, model, loss_fn, device):
    model.eval()
    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    num_batches = 0

    positive_dice_sum = 0.0
    positive_iou_sum = 0.0
    num_positive_batches = 0

    print("  Validating...", end="", flush=True)
    with torch.no_grad():
        for batch_idx, (data, targets) in enumerate(loader):
            data = data.to(device)
            targets = targets.to(device)

            with torch.amp.autocast(device_type='cuda' if device == 'cuda' else 'cpu'):
                predictions = model(data)
                loss = loss_fn(predictions, targets)

            total_loss += loss.item()
            pred_classes = torch.argmax(predictions, dim=1)

            batch_dice, batch_iou = compute_dice_iou(pred_classes, targets)

            total_dice += batch_dice
            total_iou += batch_iou
            num_batches += 1

            if targets.sum() > 0:
                positive_dice_sum += batch_dice
                positive_iou_sum += batch_iou
                num_positive_batches += 1

            if (batch_idx + 1) % 20 == 0:
                print(".", end="", flush=True)

    print(" done")
    avg_loss = total_loss / num_batches
    avg_dice = total_dice / num_batches
    avg_iou = total_iou / num_batches

    pos_dice = positive_dice_sum / num_positive_batches if num_positive_batches > 0 else 0.0
    pos_iou = positive_iou_sum / num_positive_batches if num_positive_batches > 0 else 0.0

    return {
        'loss': avg_loss,
        'dice': avg_dice,
        'iou': avg_iou,
        'dice_positive': pos_dice,
        'iou_positive': pos_iou,
        'num_positive_batches': num_positive_batches,
    }


class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 0.001, mode: str = 'max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.should_stop = False

    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop


def save_checkpoint(model, optimizer, epoch, metrics, filename, is_best=False):
    checkpoint = {
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "metrics": metrics,
    }
    torch.save(checkpoint, filename)
    if is_best:
        best_path = filename.replace('.pth.tar', '_best.pth.tar')
        torch.save(checkpoint, best_path)


def main():
    from visualize import save_predictions_as_imgs

    args = parse_args()
    seed_everything(args.seed)

    checkpoint_name = args.checkpoint_name or str(checkpoint_path(args.model, j=args.J, best=False, subset=args.subset < 1.0))
    checkpoint_name = str(ensure_parent(checkpoint_name))
    history_name = str(history_path(checkpoint_name))

    print(f"Using device: {DEVICE}")
    print(f"Seed: {args.seed}")
    print(f"Model: {args.model.upper()}")
    print(f"Training config: LR={args.lr}, Batch={args.batch_size}, Epochs={args.epochs}")
    print(f"Regularization: augment={args.augment}, weight_decay={args.weight_decay}, dropout={args.dropout}")
    print(f"Early stopping: patience={args.patience}, min_delta={MIN_DELTA}")
    print(f"Checkpoint: {checkpoint_name}")

    img_size = (IMG_HEIGHT, IMG_WIDTH)
    if args.model == 'scattering':
        model = ScatteringUNet(n_channels=1, n_classes=2, img_size=img_size, dropout=args.dropout, J=args.J).to(DEVICE)
        print(f"Scattering J={args.J} ({'9ch/2x' if args.J == 1 else '81ch/4x'})")
    elif args.model == 'covariant':
        model = CovariantScatteringUNet(n_channels=1, n_classes=2, img_size=img_size, dropout=args.dropout).to(DEVICE)
    else:
        model = UNet(n_channels=1, n_classes=2, dropout=args.dropout).to(DEVICE)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    loss_fn = CombinedLoss(ce_weight=0.1, dice_weight=0.9)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5
    )
    scaler = torch.amp.GradScaler('cuda' if DEVICE == 'cuda' else 'cpu')

    train_loader, val_loader, test_loader = get_lidc_loaders(
        args.data_dir,
        batch_size=args.batch_size,
        img_size=img_size,
        num_workers=args.num_workers,
        balance_train=True,
        balance_val=args.balance_val,
        augment=args.augment,
        seed=args.seed,
    )

    if args.subset < 1.0:
        def subset_loader(loader, fraction):
            dataset = loader.dataset
            n = int(len(dataset) * fraction)
            # Random indices so subset isn't biased toward first N samples
            indices = torch.randperm(len(dataset))[:n].tolist()
            return DataLoader(
                Subset(dataset, indices),
                batch_size=loader.batch_size,
                shuffle=True,
                num_workers=loader.num_workers,
                pin_memory=loader.pin_memory,
                persistent_workers=loader.num_workers > 0,
            )

        train_loader = subset_loader(train_loader, args.subset)
        val_loader = subset_loader(val_loader, args.subset)
        test_loader = subset_loader(test_loader, args.subset)
        print(f"*** SUBSET MODE: using {args.subset*100:.0f}% of data ***")

    print(f"Train: {len(train_loader)} batches, Val: {len(val_loader)} batches, Test: {len(test_loader)} batches")

    early_stopping = EarlyStopping(patience=args.patience, min_delta=MIN_DELTA, mode='max')
    best_dice = 0.0
    history = {'model': args.model, 'train_loss': [], 'train_dice': [], 'val_loss': [], 'val_dice': [], 'val_iou': [], 'lr': []}

    print("\n" + "="*60)
    print("Starting training...")
    print("="*60)

    for epoch in range(args.epochs):
        current_lr = optimizer.param_groups[0]['lr']
        print(f"\nEpoch {epoch+1}/{args.epochs} (lr={current_lr:.2e})")
        print("-" * 40)

        train_loss, train_dice = train_fn(train_loader, model, optimizer, loss_fn, scaler, DEVICE)
        val_metrics = validate_fn(val_loader, model, loss_fn, DEVICE)
        scheduler.step(val_metrics['dice_positive'])

        history['train_loss'].append(train_loss)
        history['train_dice'].append(train_dice)
        history['val_loss'].append(val_metrics['loss'])
        history['val_dice'].append(val_metrics['dice_positive'])
        history['val_iou'].append(val_metrics['iou_positive'])
        history['lr'].append(current_lr)

        print(f"\n  Train Loss: {train_loss:.4f} | Train Dice: {train_dice:.4f}")
        print(f"  Val Loss:   {val_metrics['loss']:.4f} | Val Dice:  {val_metrics['dice_positive']:.4f} | Val IoU: {val_metrics['iou_positive']:.4f}")

        is_best = val_metrics['dice_positive'] > best_dice
        if is_best:
            best_dice = val_metrics['dice_positive']
            print(f"  *** New best model (Dice: {best_dice:.4f}) ***")

        save_checkpoint(
            model, optimizer, epoch, val_metrics,
            checkpoint_name, is_best=is_best
        )

        if (epoch + 1) % 5 == 0:
            os.makedirs(args.prediction_dir, exist_ok=True)
            save_predictions_as_imgs(
                test_loader, model, folder=args.prediction_dir,
                device=DEVICE, name=f"epoch_{epoch+1}_predictions.png"
            )

        if early_stopping(val_metrics['dice_positive']):
            print(f"\nEarly stopping triggered after {epoch+1} epochs")
            break

    best_checkpoint = checkpoint_name.replace('.pth.tar', '_best.pth.tar')
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"Model: {args.model.upper()}")
    print(f"Best validation Dice: {best_dice:.4f}")
    print(f"Total epochs: {epoch+1}")
    print(f"Best model saved to: {best_checkpoint}")

    ensure_parent(history_name)
    with open(history_name, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"Training history saved to: {history_name}")


if __name__ == "__main__":
    main()
