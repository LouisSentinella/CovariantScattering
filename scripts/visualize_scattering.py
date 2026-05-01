import argparse
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from covariant_scattering.models import ScatteringUNet
from covariant_scattering.config import DEFAULT_DATA_DIR, DEFAULT_OUTPUT_DIR

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def find_real_data(data_dir=DEFAULT_DATA_DIR, find_positive=True):
    base = Path(data_dir)
    images_dir = base / "images" / "train"
    masks_dir = base / "masks" / "train"

    if images_dir.exists() and masks_dir.exists():
        image_files = sorted(images_dir.glob("*.npy"))
        mask_files = sorted(masks_dir.glob("*.npy"))
        if image_files and len(image_files) == len(mask_files):
            print(f"Found {len(image_files)} image/mask pairs in {base}")
            if not find_positive:
                return image_files[0], mask_files[0]
            print("Searching for a positive sample...")
            for img_file, mask_file in zip(image_files, mask_files):
                mask = np.load(str(mask_file))
                if mask.sum() > 0 and random.random() >= 0.7:
                    print(f"Found positive sample: {img_file.name}")
                    return img_file, mask_file
            print("No positive sample found in this directory.")
    return None, None

def visualize_scattering_coefficients(image_np, mask_np, save_prefix="scattering", show_mask=True, output_dir=DEFAULT_OUTPUT_DIR / "analysis"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if image_np is None:
        raise ValueError("image_np cannot be None. Synthetic data generation is disabled.")

    if image_np.shape[0] != 256 or image_np.shape[1] != 256:
        from scipy.ndimage import zoom
        scale = (256 / image_np.shape[0], 256 / image_np.shape[1])
        image_np = zoom(image_np, scale, order=1)
        if mask_np is not None:
            mask_np = zoom(mask_np, scale, order=0)
    
    image_np = (image_np - image_np.min()) / (image_np.max() - image_np.min() + 1e-8)
    data_source = "Real CT Scan"
    
    image = torch.from_numpy(image_np).float().unsqueeze(0).unsqueeze(0).to(DEVICE)
    print(f"Image shape: {image.shape}")
    if mask_np is not None:
        print(f"Mask shape: {mask_np.shape}, Nodule pixels: {int(mask_np.sum())}")
    
    print("Initializing ScatteringUNet...")
    model = ScatteringUNet(n_channels=1, n_classes=2, img_size=(256, 256)).to(DEVICE)
    model.eval()
    
    with torch.no_grad():
        s_coeffs = model.scattering(image)
        print(f"Scattering coefficients shape: {s_coeffs.shape}")
        B, C, K, H, W = s_coeffs.shape
        s_out = s_coeffs.view(B, C * K, H, W)
    
    image_np_display = image.squeeze().cpu().numpy()
    s_out_np = s_out.squeeze().cpu().numpy()
    
    print(f"Visualizing {K} scattering coefficients...")
    
    plt.figure(figsize=(20, 22))
    
    ax_orig = plt.subplot(10, 9, (1, 5))
    im_orig = ax_orig.imshow(image_np_display, cmap='gray')
    
    if mask_np is not None and show_mask:
        mask_overlay = np.ma.masked_where(mask_np < 0.5, mask_np)
        ax_orig.imshow(mask_overlay, cmap='Reds', alpha=0.4, vmin=0, vmax=1)
        title = f'Original Image ({data_source}) + Nodule Mask'
    else:
        title = f'Original Image ({data_source})'
    
    ax_orig.set_title(title, fontsize=12, fontweight='bold')
    ax_orig.axis('off')
    plt.colorbar(im_orig, ax=ax_orig, fraction=0.046)
    
    for i in range(K):
        row = (i // 9) + 1
        col = i % 9
        ax = plt.subplot(10, 9, row * 9 + col + 1)
        
        coeff = s_out_np[i]
        im = ax.imshow(coeff, cmap='viridis')
        ax.set_title(f'{i}', fontsize=7)
        ax.axis('off')
        
        if col == 0:
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    mask_str = " + Mask Overlay" if (mask_np is not None and show_mask) else ""
    title = f'Scattering Transform: 81 Multi-Scale, Multi-Orientation Features (J=2, L=8)\n{data_source}{mask_str}'
    plt.suptitle(title, fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    save_path = output_dir / f"{save_prefix}_visualization.png"
    print(f"Saving to {save_path}...")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved {save_path}")
    plt.close()
    
    create_analysis_plot(s_out_np, image_np_display, mask_np, data_source, save_prefix, show_mask, output_dir)

def create_analysis_plot(s_out_np, original_image, mask_np, data_source, save_prefix, show_mask=True, output_dir=DEFAULT_OUTPUT_DIR / "analysis"):
    """Create detailed analysis visualization."""
    plt.figure(figsize=(16, 10))
    
    ax1 = plt.subplot(2, 4, 1)
    ax1.imshow(original_image, cmap='gray')
    
    if mask_np is not None and show_mask:
        mask_overlay = np.ma.masked_where(mask_np < 0.5, mask_np)
        ax1.imshow(mask_overlay, cmap='Reds', alpha=0.4, vmin=0, vmax=1)
        ax1.set_title(f'{data_source}\n+ Nodule Mask', fontweight='bold', fontsize=10)
    else:
        ax1.set_title(f'{data_source}', fontweight='bold')
    ax1.axis('off')
    
    ax2 = plt.subplot(2, 4, 5)
    mean_energy = np.mean(s_out_np ** 2, axis=(1, 2))
    ax2.bar(range(len(mean_energy)), mean_energy, color='steelblue', alpha=0.7, width=0.8)
    ax2.set_xlabel('Coefficient Index', fontsize=10)
    ax2.set_ylabel('Mean Energy', fontsize=10)
    ax2.set_title('Energy Across All 81 Coefficients', fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.set_xlim(-1, 81)
    
    selected_indices = [1, 9, 17, 40, 60, 75]
    titles = ['Low Freq', 'Scale 1, Orient 0', 'Scale 1, Orient 8', 
              'Scale 2, Mid Orient', 'Scale 2, Orient 12', 'High Freq Detail']
    
    for idx, (coef_idx, title) in enumerate(zip(selected_indices, titles)):
        ax = plt.subplot(2, 4, idx + 2)
        im = ax.imshow(s_out_np[coef_idx], cmap='viridis')
        ax.set_title(f'Coef {coef_idx}: {title}', fontsize=9, fontweight='bold')
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046)
    
    mask_str = " + Mask Overlay" if (mask_np is not None and show_mask) else ""
    plt.suptitle(f'Scattering Analysis - {data_source}{mask_str}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_path = Path(output_dir) / f"{save_prefix}_analysis.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved {save_path}")
    plt.close()

def parse_args():
    parser = argparse.ArgumentParser(description="Visualize scattering coefficients for a positive LIDC slice")
    parser.add_argument("--data_dir", default=str(DEFAULT_DATA_DIR), help="Preprocessed LIDC-IDRI directory")
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR / "analysis"), help="Output directory")
    parser.add_argument("--save_prefix", default="positive_sample_with_mask")
    parser.add_argument("--no_mask", action="store_true", help="Do not overlay the ground-truth mask")
    return parser.parse_args()


def main():
    args = parse_args()
    img_file, mask_file = find_real_data(args.data_dir, find_positive=True)
    if not (img_file and mask_file):
        print("No positive CT slice found. Check --data_dir.")
        sys.exit(1)

    try:
        image_data = np.load(str(img_file))
        mask_data = np.load(str(mask_file))
        print(f"Using image={img_file.name}, mask={mask_file.name}")
        visualize_scattering_coefficients(
            image_data,
            mask_data,
            save_prefix=args.save_prefix,
            show_mask=not args.no_mask,
            output_dir=args.output_dir,
        )
    except Exception as exc:
        print(f"Error loading or visualizing data: {exc}")
        raise


if __name__ == "__main__":
    main()
