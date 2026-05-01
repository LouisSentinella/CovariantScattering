
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
import glob
from typing import Tuple
import pickle
import hashlib
import random

from PIL import Image
from torchvision import tv_tensors
from torchvision.transforms import v2


def get_training_transforms():
    return v2.Compose([
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomVerticalFlip(p=0.5),
        v2.RandomRotation(degrees=15),
    ])


class LIDCIDRIDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        mode: str = 'preprocessed',
        split: str = 'train',
        transform=None,
        target_transform=None,
        joint_transform=None,
        img_size: Tuple[int, int] = (256, 256),
        normalize: bool = True,
        window_center: int = -600,
        window_width: int = 1500,
        balance_classes: bool = False,
        positive_ratio: float = 0.3,
        seed: int = 42,
    ):
        self.root_dir = Path(root_dir)
        self.mode = mode
        self.split = split
        self.transform = transform
        self.target_transform = target_transform
        self.joint_transform = joint_transform
        self.img_size = img_size
        self.normalize = normalize
        self.window_center = window_center
        self.window_width = window_width
        self.balance_classes = balance_classes
        self.positive_ratio = positive_ratio
        self.seed = seed

        if mode == 'preprocessed':
            self.images_dir = self.root_dir / 'images' / split
            self.masks_dir = self.root_dir / 'masks' / split
            
            self.image_files = sorted(glob.glob(str(self.images_dir / '*.npy')))
            self.mask_files = sorted(glob.glob(str(self.masks_dir / '*.npy')))
            
            if len(self.image_files) == 0:
                raise ValueError(f"No .npy files found in {self.images_dir}. "
                               f"Please preprocess the dataset first using preprocess_lidc.py")
            
            if len(self.image_files) != len(self.mask_files):
                raise ValueError(f"Mismatch between images ({len(self.image_files)}) "
                               f"and masks ({len(self.mask_files)})")
            
            if self.balance_classes:
                print(f"Balancing classes for {split} split...")
                self._balance_dataset()

    def __len__(self) -> int:
        return len(self.image_files)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image = np.load(self.image_files[idx])
        mask = np.load(self.mask_files[idx])

        if self.normalize:
            image = self._apply_window(image, self.window_center, self.window_width)
        
        if image.shape != self.img_size:
            image = self._resize(image, self.img_size)
            mask = self._resize(mask, self.img_size, is_mask=True)

        image = torch.from_numpy(image).unsqueeze(0).float()
        mask = torch.from_numpy(mask).long()

        if self.joint_transform:
            image = tv_tensors.Image(image)
            mask = tv_tensors.Mask(mask)
            image, mask = self.joint_transform(image, mask)

        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            mask = self.target_transform(mask)

        return image, mask
    
    def _apply_window(self, image: np.ndarray, center: int, width: int) -> np.ndarray:
        img_min = center - width // 2
        img_max = center + width // 2
        
        image = np.clip(image, img_min, img_max)
        image = (image - img_min) / (img_max - img_min)
        
        return image.astype(np.float32)
    
    def _resize(self, image: np.ndarray, size: Tuple[int, int], is_mask: bool = False) -> np.ndarray:
        pil_image = Image.fromarray(image)
        resample = Image.NEAREST if is_mask else Image.BILINEAR
        pil_image = pil_image.resize((size[1], size[0]), resample=resample)
        return np.array(pil_image)

    def _balance_dataset(self):
        cache_key = f"{self.split}_{len(self.mask_files)}"
        cache_hash = hashlib.md5(cache_key.encode()).hexdigest()[:8]
        cache_file = self.root_dir / f".balance_cache_{self.split}_{cache_hash}.pkl"
        
        if cache_file.exists():
            print("  Loading cached positive/negative indices...")
            try:
                with open(cache_file, 'rb') as f:
                    cache_data = pickle.load(f)
                    positive_indices = cache_data['positive_indices']
                    negative_indices = cache_data['negative_indices']
                    print(f"  Loaded {len(positive_indices)} positive and {len(negative_indices)} negative from cache")
            except Exception as e:
                print(f"  Cache load failed ({e}), rescanning...")
                positive_indices, negative_indices = self._scan_masks()
                self._save_cache(cache_file, positive_indices, negative_indices)
        else:
            print("  No cache found, scanning masks to identify positive samples...")
            positive_indices, negative_indices = self._scan_masks()
            self._save_cache(cache_file, positive_indices, negative_indices)
        
        num_positives = len(positive_indices)
        num_negatives = len(negative_indices)
        
        print(f"  Original positive ratio: {num_positives/(num_positives+num_negatives)*100:.1f}%")
        
        target_negatives = int(num_positives * (1 - self.positive_ratio) / self.positive_ratio)

        # Seed here so both subsampling and shuffle are reproducible from the same seed.
        # Using self.seed means the global --seed propagates all the way down.
        random.seed(self.seed)
        if target_negatives < num_negatives:
            negative_indices = random.sample(negative_indices, target_negatives)

        balanced_indices = positive_indices + negative_indices
        random.shuffle(balanced_indices)
        
        self.image_files = [self.image_files[i] for i in balanced_indices]
        self.mask_files = [self.mask_files[i] for i in balanced_indices]
        
        final_positives = len(positive_indices)
        final_negatives = len(negative_indices)
        final_ratio = final_positives / (final_positives + final_negatives)
        
        print(f"  Balanced to {len(self.image_files)} samples")
        print(f"  New positive ratio: {final_ratio*100:.1f}%")
    
    def _scan_masks(self):
        positive_indices = []
        negative_indices = []
        
        for idx, mask_file in enumerate(self.mask_files):
            if idx % 10000 == 0 and idx > 0:
                print(f"    Scanned {idx}/{len(self.mask_files)} files...")
            mask = np.load(mask_file)
            if mask.max() > 0:
                positive_indices.append(idx)
            else:
                negative_indices.append(idx)
        
        print(f"  Found {len(positive_indices)} positive and {len(negative_indices)} negative samples")
        return positive_indices, negative_indices
    
    def _save_cache(self, cache_file, positive_indices, negative_indices):
        try:
            cache_data = {
                'positive_indices': positive_indices,
                'negative_indices': negative_indices
            }
            with open(cache_file, 'wb') as f:
                pickle.dump(cache_data, f)
            print(f"  Saved cache to {cache_file.name}")
        except Exception as e:
            print(f"  Warning: Could not save cache: {e}")


def get_lidc_loaders(
    root_dir: str,
    batch_size: int = 16,
    img_size: Tuple[int, int] = (256, 256),
    num_workers: int = 0,
    mode: str = 'preprocessed',
    balance_train: bool = True,
    balance_val: bool = False,
    balance_test: bool = False,
    positive_ratio: float = 0.3,
    augment: bool = True,
    seed: int = 42,
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    train_transform = get_training_transforms() if augment else None

    train_ds = LIDCIDRIDataset(
        root_dir=root_dir,
        mode=mode,
        split='train',
        img_size=img_size,
        balance_classes=balance_train,
        positive_ratio=positive_ratio,
        joint_transform=train_transform,
        seed=seed,
    )

    val_ds = LIDCIDRIDataset(
        root_dir=root_dir,
        mode=mode,
        split='val',
        img_size=img_size,
        balance_classes=balance_val,
        positive_ratio=positive_ratio,
        seed=seed,
    )

    test_ds = LIDCIDRIDataset(
        root_dir=root_dir,
        mode=mode,
        split='test',
        img_size=img_size,
        balance_classes=balance_test,
        positive_ratio=positive_ratio,
        seed=seed,
    )

    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    val_loader = torch.utils.data.DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    test_loader = torch.utils.data.DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader
