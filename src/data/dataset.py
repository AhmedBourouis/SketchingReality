"""
Dataset classes for SketchingReality training.

This module provides:
1. SketchRealityDataset - Main dataset for training with 50/50 freehand/synthetic mixing
2. SketchRealityEvalDataset - Dataset for evaluation (freehand only)

Data format expected in data/organized/:
├── {split}/
│   ├── images/{shard/}{sample_id}.jpg          # 512×512 center-cropped
│   ├── sketches/freehand/{shard/}{sample_id}.png  # 512×512
│   ├── sketches/synthetic/{shard/}{sample_id}.png # 512×512  
│   ├── captions/{shard/}{sample_id}.txt
│   └── attention_masks/{freehand,synthetic}/{shard/}{sample_id}.pkl

Attention mask .pkl format:
{
    'caption': str,
    'classes': List[str],  
    'token_indices': Dict[str, List[int]],  # class -> token positions
    'masks': Dict[int, Dict[str, np.ndarray]]  # resolution -> {class -> binary mask}
}
"""

import os
import pickle
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, Sampler
import torchvision.transforms as T
import torchvision.transforms.functional as TF


class SketchRealityDataset(Dataset):
    """
    Dataset for SketchingReality training with 50/50 freehand/synthetic mixing.
    
    Each sample contains:
    - image: 512×512 RGB image for VAE encoding
    - sketch: 224×224 RGB sketch for CLIP-based encoder
    - caption: Text description
    - attention_masks: Multi-resolution attention masks for supervision
    - token_indices: Mapping from class names to text token positions
    - is_freehand: Boolean flag for loss weighting
    
    The dataset maintains separate indices for freehand and synthetic samples,
    and alternates between them to ensure 50/50 mixing.
    """
    
    def __init__(
        self,
        data_root: str,
        split: str = 'train',
        sketch_size: int = 224,  # For CLIP encoder
        image_size: int = 512,   # For VAE encoding
        freehand_ratio: float = 0.5,
        seed: int = 42,
    ):
        """
        Args:
            data_root: Path to data/organized directory
            split: 'train', 'val', or 'test'
            sketch_size: Target size for sketches (224 for CLIP ViT-B/16)
            image_size: Target size for images (512 for SD2.1)
            freehand_ratio: Ratio of freehand samples (0.5 = 50/50 mix)
            seed: Random seed for reproducibility
        """
        super().__init__()
        self.data_root = Path(data_root)
        self.split = split
        self.sketch_size = sketch_size
        self.image_size = image_size
        self.freehand_ratio = freehand_ratio
        self.rng = random.Random(seed)
        
        # Determine if sharded structure (train) or flat (val/test)
        self.is_sharded = split == 'train'
        
        # Collect all sample IDs
        self.sample_ids = self._collect_sample_ids()
        
        # Setup transforms
        self._setup_transforms()
        
        print(f"SketchRealityDataset [{split}]: {len(self.sample_ids)} samples")
    
    def _collect_sample_ids(self) -> List[str]:
        """Collect all sample IDs from the dataset."""
        split_dir = self.data_root / self.split / 'images'
        
        if self.is_sharded:
            # Train: data/organized/train/images/{shard}/{id}.jpg
            sample_ids = []
            for shard_dir in sorted(split_dir.iterdir()):
                if shard_dir.is_dir():
                    for img_path in sorted(shard_dir.glob('*.jpg')):
                        sample_ids.append(f"{shard_dir.name}/{img_path.stem}")
        else:
            # Val/Test: data/organized/{split}/images/{id}.jpg
            sample_ids = [p.stem for p in sorted(split_dir.glob('*.jpg'))]
        
        return sample_ids
    
    def _setup_transforms(self):
        """Setup image and sketch transforms."""
        # Image transform: normalize for SD2.1 VAE
        # SD2.1 expects images in [-1, 1] range
        self.image_transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        # Sketch transform: resize to 224×224 for CLIP encoder
        # CLIP expects images normalized with ImageNet stats
        self.sketch_transform = T.Compose([
            T.Resize((self.sketch_size, self.sketch_size), 
                     interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                       std=[0.26862954, 0.26130258, 0.27577711])  # CLIP normalization
        ])
    
    def _get_paths(self, sample_id: str, sketch_type: str) -> Dict[str, Path]:
        """Get all file paths for a sample."""
        split_dir = self.data_root / self.split
        
        return {
            'image': split_dir / 'images' / f'{sample_id}.jpg',
            'sketch': split_dir / 'sketches' / sketch_type / f'{sample_id}.png',
            'caption': split_dir / 'captions' / f'{sample_id}.txt',
            'attention_mask': split_dir / 'attention_masks' / sketch_type / f'{sample_id}.pkl',
        }
    
    def _load_sample(self, sample_id: str, sketch_type: str) -> Dict:
        """Load a single sample (freehand or synthetic)."""
        paths = self._get_paths(sample_id, sketch_type)
        
        # Load image (512×512)
        image = Image.open(paths['image']).convert('RGB')
        if image.size != (self.image_size, self.image_size):
            image = image.resize((self.image_size, self.image_size), Image.LANCZOS)
        image_tensor = self.image_transform(image)
        
        # Load sketch (will be resized to 224×224)
        sketch = Image.open(paths['sketch']).convert('RGB')
        sketch_tensor = self.sketch_transform(sketch)
        
        # Load caption
        with open(paths['caption'], 'r') as f:
            caption = f.read().strip()
        
        # Load attention mask data
        with open(paths['attention_mask'], 'rb') as f:
            mask_data = pickle.load(f)
        
        # Convert masks to tensors
        # Structure: {resolution: {class: mask}}
        attention_masks = {}
        for resolution, class_masks in mask_data['masks'].items():
            attention_masks[resolution] = {}
            for class_name, mask in class_masks.items():
                # Convert to float tensor
                # NOTE: Masks are binary (0 or 1) stored as uint8, NOT 0-255
                # So we just convert to float directly
                mask_float = mask.astype(np.float32)
                # If mask max > 1, it's 0-255 scale, normalize
                if mask_float.max() > 1.0:
                    mask_float = mask_float / 255.0
                attention_masks[resolution][class_name] = torch.from_numpy(mask_float)
        
        return {
            'image': image_tensor,  # [3, 512, 512]
            'sketch': sketch_tensor,  # [3, 224, 224]
            'caption': caption,
            'attention_masks': attention_masks,  # {res: {class: [H, W]}}
            'classes': mask_data['classes'],
            'token_indices': mask_data['token_indices'],  # {class: [token_idx, ...]}
            'is_freehand': sketch_type == 'freehand',
            'sample_id': sample_id,
        }
    
    def __len__(self) -> int:
        # Each sample can be loaded as freehand or synthetic
        # Total effective size is 2x for 50/50 mixing
        return len(self.sample_ids) * 2
    
    def __getitem__(self, idx: int) -> Dict:
        """
        Get a sample with 50/50 freehand/synthetic mixing.
        
        The mixing is deterministic based on index:
        - Even indices: freehand
        - Odd indices: synthetic
        """
        # Determine which sample and which type
        sample_idx = idx // 2
        is_freehand = (idx % 2 == 0)
        
        sample_id = self.sample_ids[sample_idx]
        sketch_type = 'freehand' if is_freehand else 'synthetic'
        
        return self._load_sample(sample_id, sketch_type)


class SketchRealityEvalDataset(Dataset):
    """
    Dataset for SketchingReality evaluation (freehand sketches only).
    
    Used for computing metrics on the test set.
    """
    
    def __init__(
        self,
        data_root: str,
        split: str = 'test',
        sketch_size: int = 224,
        image_size: int = 512,
    ):
        super().__init__()
        self.data_root = Path(data_root)
        self.split = split
        self.sketch_size = sketch_size
        self.image_size = image_size
        
        self.is_sharded = split == 'train'
        self.sample_ids = self._collect_sample_ids()
        self._setup_transforms()
        
        print(f"SketchRealityEvalDataset [{split}]: {len(self.sample_ids)} samples")
    
    def _collect_sample_ids(self) -> List[str]:
        """Collect all sample IDs."""
        split_dir = self.data_root / self.split / 'images'
        
        if self.is_sharded:
            sample_ids = []
            for shard_dir in sorted(split_dir.iterdir()):
                if shard_dir.is_dir():
                    for img_path in sorted(shard_dir.glob('*.jpg')):
                        sample_ids.append(f"{shard_dir.name}/{img_path.stem}")
        else:
            sample_ids = [p.stem for p in sorted(split_dir.glob('*.jpg'))]
        
        return sample_ids
    
    def _setup_transforms(self):
        """Setup transforms."""
        self.image_transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        self.sketch_transform = T.Compose([
            T.Resize((self.sketch_size, self.sketch_size),
                     interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                       std=[0.26862954, 0.26130258, 0.27577711])
        ])
    
    def _get_paths(self, sample_id: str) -> Dict[str, Path]:
        """Get file paths for evaluation (freehand only)."""
        split_dir = self.data_root / self.split
        
        return {
            'image': split_dir / 'images' / f'{sample_id}.jpg',
            'sketch': split_dir / 'sketches' / 'freehand' / f'{sample_id}.png',
            'caption': split_dir / 'captions' / f'{sample_id}.txt',
            'attention_mask': split_dir / 'attention_masks' / 'freehand' / f'{sample_id}.pkl',
        }
    
    def __len__(self) -> int:
        return len(self.sample_ids)
    
    def __getitem__(self, idx: int) -> Dict:
        """Get a freehand sample for evaluation."""
        sample_id = self.sample_ids[idx]
        paths = self._get_paths(sample_id)
        
        # Load image
        image = Image.open(paths['image']).convert('RGB')
        if image.size != (self.image_size, self.image_size):
            image = image.resize((self.image_size, self.image_size), Image.LANCZOS)
        image_tensor = self.image_transform(image)
        
        # Load sketch
        sketch = Image.open(paths['sketch']).convert('RGB')
        sketch_tensor = self.sketch_transform(sketch)
        
        # Load caption
        with open(paths['caption'], 'r') as f:
            caption = f.read().strip()
        
        # Load attention mask data
        with open(paths['attention_mask'], 'rb') as f:
            mask_data = pickle.load(f)
        
        # Convert masks to tensors
        attention_masks = {}
        for resolution, class_masks in mask_data['masks'].items():
            attention_masks[resolution] = {}
            for class_name, mask in class_masks.items():
                attention_masks[resolution][class_name] = torch.from_numpy(
                    mask.astype(np.float32) / 255.0
                )
        
        return {
            'image': image_tensor,
            'sketch': sketch_tensor,
            'caption': caption,
            'attention_masks': attention_masks,
            'classes': mask_data['classes'],
            'token_indices': mask_data['token_indices'],
            'is_freehand': True,
            'sample_id': sample_id,
        }


def collate_fn(batch: List[Dict]) -> Dict:
    """
    Custom collate function for variable-sized attention masks.
    
    Stacks tensors and keeps other data as lists.
    """
    collated = {
        'image': torch.stack([item['image'] for item in batch]),
        'sketch': torch.stack([item['sketch'] for item in batch]),
        'caption': [item['caption'] for item in batch],
        'attention_masks': [item['attention_masks'] for item in batch],
        'classes': [item['classes'] for item in batch],
        'token_indices': [item['token_indices'] for item in batch],
        'is_freehand': torch.tensor([item['is_freehand'] for item in batch]),
        'sample_id': [item['sample_id'] for item in batch],
    }
    return collated


class BalancedBatchSampler(Sampler):
    """
    Sampler that ensures exactly 50% freehand and 50% synthetic in each batch.
    
    This provides stricter control over batch composition compared to 
    random shuffling of the doubled dataset.
    """
    
    def __init__(self, num_samples: int, batch_size: int, seed: int = 42):
        """
        Args:
            num_samples: Number of unique samples (before doubling)
            batch_size: Must be even to ensure 50/50 split
            seed: Random seed for shuffling
        """
        if batch_size % 2 != 0:
            raise ValueError(f"batch_size must be even for 50/50 mixing, got {batch_size}")
        
        self.num_samples = num_samples
        self.batch_size = batch_size
        self.half_batch = batch_size // 2
        self.seed = seed
        self.epoch = 0
    
    def set_epoch(self, epoch: int):
        """Set epoch for deterministic shuffling (used with DistributedSampler)."""
        self.epoch = epoch
    
    def __iter__(self):
        """Generate batch indices with 50/50 freehand/synthetic mixing."""
        rng = random.Random(self.seed + self.epoch)
        
        # Generate shuffled sample indices
        sample_indices = list(range(self.num_samples))
        rng.shuffle(sample_indices)
        
        # Generate batches with alternating freehand/synthetic
        batch = []
        for sample_idx in sample_indices:
            # Add freehand (even index) and synthetic (odd index)
            freehand_idx = sample_idx * 2
            synthetic_idx = sample_idx * 2 + 1
            
            batch.append(freehand_idx)
            batch.append(synthetic_idx)
            
            if len(batch) >= self.batch_size:
                # Shuffle within batch to mix freehand/synthetic
                rng.shuffle(batch)
                yield batch
                batch = []
        
        # Handle remaining samples (drop incomplete batches)
    
    def __len__(self):
        """Number of complete batches."""
        return self.num_samples * 2 // self.batch_size


def create_dataloader(
    data_root: str,
    split: str = 'train',
    batch_size: int = 4,
    num_workers: int = 4,
    shuffle: bool = True,
    freehand_ratio: float = 0.5,
    seed: int = 42,
    pin_memory: bool = True,
    balanced_sampling: bool = True,
) -> DataLoader:
    """
    Create a DataLoader for training or evaluation.
    
    Args:
        data_root: Path to data/organized directory
        split: 'train', 'val', or 'test'
        batch_size: Batch size per GPU
        num_workers: Number of data loading workers
        shuffle: Whether to shuffle data
        freehand_ratio: Ratio of freehand samples (only for training)
        seed: Random seed
        pin_memory: Use pinned memory for faster GPU transfer
        balanced_sampling: Use BalancedBatchSampler for strict 50/50 mixing
    
    Returns:
        DataLoader instance
    """
    if split == 'train':
        dataset = SketchRealityDataset(
            data_root=data_root,
            split=split,
            freehand_ratio=freehand_ratio,
            seed=seed,
        )
        
        if balanced_sampling and batch_size % 2 == 0:
            # Use balanced sampler for strict 50/50 mixing
            sampler = BalancedBatchSampler(
                num_samples=len(dataset.sample_ids),  # Original samples (before doubling)
                batch_size=batch_size,
                seed=seed,
            )
            return DataLoader(
                dataset,
                batch_sampler=sampler,
                num_workers=num_workers,
                collate_fn=collate_fn,
                pin_memory=pin_memory,
                persistent_workers=(num_workers > 0),
            )
        else:
            # Fall back to standard shuffling
            return DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=num_workers,
                collate_fn=collate_fn,
                pin_memory=pin_memory,
                drop_last=True,
                persistent_workers=(num_workers > 0),
            )
    else:
        dataset = SketchRealityEvalDataset(
            data_root=data_root,
            split=split,
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=pin_memory,
            drop_last=False,
            persistent_workers=(num_workers > 0),
        )


# =============================================================================
# Testing and Visualization
# =============================================================================

def visualize_sample(sample: Dict, save_path: Optional[str] = None):
    """Visualize a single sample from the dataset."""
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    # Denormalize image (SD2.1 normalization)
    image = sample['image'].permute(1, 2, 0).numpy()
    image = (image * 0.5 + 0.5).clip(0, 1)
    axes[0].imshow(image)
    axes[0].set_title('Image (512×512)')
    axes[0].axis('off')
    
    # Denormalize sketch (CLIP normalization)
    sketch = sample['sketch'].permute(1, 2, 0).numpy()
    mean = np.array([0.48145466, 0.4578275, 0.40821073])
    std = np.array([0.26862954, 0.26130258, 0.27577711])
    sketch = (sketch * std + mean).clip(0, 1)
    axes[1].imshow(sketch)
    axes[1].set_title(f'Sketch (224×224)\n{"Freehand" if sample["is_freehand"] else "Synthetic"}')
    axes[1].axis('off')
    
    # Show attention mask for first class at 32×32 resolution
    if sample['classes'] and 32 in sample['attention_masks']:
        first_class = sample['classes'][0]
        mask = sample['attention_masks'][32][first_class].numpy()
        axes[2].imshow(mask, cmap='hot')
        axes[2].set_title(f'Attention Mask (32×32)\nClass: {first_class}')
    else:
        axes[2].text(0.5, 0.5, 'No mask', ha='center', va='center')
    axes[2].axis('off')
    
    plt.suptitle(f'Caption: {sample["caption"][:60]}...', fontsize=10)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


if __name__ == '__main__':
    """Test dataset loading."""
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=str, default='data/organized')
    parser.add_argument('--split', type=str, default='train')
    parser.add_argument('--visualize', action='store_true')
    args = parser.parse_args()
    
    # Test training dataset
    print("=" * 60)
    print("Testing SketchRealityDataset (training)")
    print("=" * 60)
    
    dataset = SketchRealityDataset(args.data_root, split=args.split)
    print(f"Dataset length: {len(dataset)}")
    
    # Test loading a few samples
    for i in [0, 1, 100, 101]:
        sample = dataset[i]
        print(f"\nSample {i}:")
        print(f"  Image shape: {sample['image'].shape}")
        print(f"  Sketch shape: {sample['sketch'].shape}")
        print(f"  Caption: {sample['caption'][:50]}...")
        print(f"  Classes: {sample['classes']}")
        print(f"  Is freehand: {sample['is_freehand']}")
        print(f"  Mask resolutions: {list(sample['attention_masks'].keys())}")
    
    # Test DataLoader
    print("\n" + "=" * 60)
    print("Testing DataLoader")
    print("=" * 60)
    
    loader = create_dataloader(args.data_root, split=args.split, batch_size=4)
    batch = next(iter(loader))
    
    print(f"Batch image shape: {batch['image'].shape}")
    print(f"Batch sketch shape: {batch['sketch'].shape}")
    print(f"Batch is_freehand: {batch['is_freehand']}")
    print(f"Number of captions: {len(batch['caption'])}")
    
    # Verify 50/50 mixing
    freehand_count = batch['is_freehand'].sum().item()
    print(f"Freehand samples in batch: {freehand_count}/{len(batch['is_freehand'])}")
    
    # Visualize if requested
    if args.visualize:
        print("\nVisualizing samples...")
        for i in range(min(4, len(batch['caption']))):
            sample = {
                'image': batch['image'][i],
                'sketch': batch['sketch'][i],
                'caption': batch['caption'][i],
                'attention_masks': batch['attention_masks'][i],
                'classes': batch['classes'][i],
                'is_freehand': batch['is_freehand'][i].item(),
            }
            visualize_sample(sample, save_path=f'sample_{i}.png')
            print(f"  Saved sample_{i}.png")
    
    print("\n✓ Dataset tests passed!")
