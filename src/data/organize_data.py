"""
Organize all data into a unified structure for SketchingReality training.

This script reorganizes data from various sources into:
data/
├── {split}/
│   ├── images/           # Center-cropped 512x512 images
│   ├── sketches/
│   │   ├── freehand/     # Freehand sketches (512x512)
│   │   └── synthetic/    # PiDiNet edge sketches (512x512)
│   ├── captions/         # Text captions
│   └── attention_masks/
│       ├── freehand/     # From Scene-Sketch-Segmentation
│       └── synthetic/    # From GroundingDINO + SAM

Usage:
    python src/data/organize_data.py
"""

import os
import sys
import shutil
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import argparse


# Project root
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent


def resize_image(src_path: Path, dst_path: Path, size: int = 512):
    """Resize an image to the target size."""
    img = Image.open(src_path)
    if img.size != (size, size):
        img = img.resize((size, size), Image.LANCZOS)
    # Save as PNG for sketches
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst_path)


def copy_file(src_path: Path, dst_path: Path):
    """Copy a file, creating parent directories if needed."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_path, dst_path)


def get_sample_ids_from_masks(mask_dir: Path, sharded: bool = False) -> list:
    """Get list of sample IDs from mask files."""
    sample_ids = []
    if sharded:
        for shard_dir in sorted(mask_dir.iterdir()):
            if shard_dir.is_dir():
                for pkl_file in shard_dir.glob('*.pkl'):
                    sample_ids.append(f"{shard_dir.name}/{pkl_file.stem}")
    else:
        for pkl_file in mask_dir.glob('*.pkl'):
            sample_ids.append(pkl_file.stem)
    return sample_ids


def organize_train(
    fscoco_dir: Path,
    synthetic_dir: Path,
    freehand_mask_dir: Path,
    output_dir: Path,
    dry_run: bool = False
):
    """Organize train split (sharded structure)."""
    print("\n" + "=" * 60)
    print("Organizing TRAIN split")
    print("=" * 60)
    
    # Get sample IDs from BOTH freehand and synthetic masks (intersection)
    train_freehand_mask_dir = freehand_mask_dir / 'train'
    train_synthetic_mask_dir = synthetic_dir / 'train' / 'attention_masks'
    
    freehand_ids = set(get_sample_ids_from_masks(train_freehand_mask_dir, sharded=True))
    synthetic_ids = set(get_sample_ids_from_masks(train_synthetic_mask_dir, sharded=True))
    
    # Only include samples that have BOTH freehand and synthetic data
    sample_ids = sorted(freehand_ids & synthetic_ids)
    
    print(f"Found {len(freehand_ids)} samples with freehand masks")
    print(f"Found {len(synthetic_ids)} samples with synthetic masks")
    print(f"Using {len(sample_ids)} samples with BOTH (intersection)")
    
    # Source directories
    fscoco_train = fscoco_dir / 'train'
    synthetic_train = synthetic_dir / 'train'
    
    # Output directories
    out_train = output_dir / 'train'
    
    stats = {'images': 0, 'freehand_sketches': 0, 'synthetic_sketches': 0, 
             'captions': 0, 'freehand_masks': 0, 'synthetic_masks': 0}
    
    for sample_id in tqdm(sample_ids, desc="Processing train"):
        # sample_id format: "shard/id" e.g., "10/000000041713"
        shard, base_id = sample_id.split('/')
        
        # 1. Images (from synthetic - already 512x512 center-cropped)
        src_img = synthetic_train / 'images' / shard / f'{base_id}.jpg'
        dst_img = out_train / 'images' / shard / f'{base_id}.jpg'
        if src_img.exists():
            if not dry_run:
                copy_file(src_img, dst_img)
            stats['images'] += 1
        
        # 2. Freehand sketches (already 512x512)
        src_sketch = fscoco_train / 'sketches' / shard / f'{base_id}.jpg'
        if not src_sketch.exists():
            src_sketch = fscoco_train / 'sketches' / shard / f'{base_id}.png'
        dst_sketch = out_train / 'sketches' / 'freehand' / shard / f'{base_id}.png'
        if src_sketch.exists():
            if not dry_run:
                # Convert to PNG if needed
                img = Image.open(src_sketch)
                dst_sketch.parent.mkdir(parents=True, exist_ok=True)
                img.save(dst_sketch)
            stats['freehand_sketches'] += 1
        
        # 3. Synthetic sketches
        src_synth = synthetic_train / 'sketches' / shard / f'{base_id}.png'
        dst_synth = out_train / 'sketches' / 'synthetic' / shard / f'{base_id}.png'
        if src_synth.exists():
            if not dry_run:
                copy_file(src_synth, dst_synth)
            stats['synthetic_sketches'] += 1
        
        # 4. Captions
        src_cap = fscoco_train / 'text' / shard / f'{base_id}.txt'
        dst_cap = out_train / 'captions' / shard / f'{base_id}.txt'
        if src_cap.exists():
            if not dry_run:
                copy_file(src_cap, dst_cap)
            stats['captions'] += 1
        
        # 5. Freehand attention masks
        src_fmask = train_freehand_mask_dir / shard / f'{base_id}.pkl'
        dst_fmask = out_train / 'attention_masks' / 'freehand' / shard / f'{base_id}.pkl'
        if src_fmask.exists():
            if not dry_run:
                copy_file(src_fmask, dst_fmask)
            stats['freehand_masks'] += 1
        
        # 6. Synthetic attention masks
        src_smask = train_synthetic_mask_dir / shard / f'{base_id}.pkl'
        dst_smask = out_train / 'attention_masks' / 'synthetic' / shard / f'{base_id}.pkl'
        if src_smask.exists():
            if not dry_run:
                copy_file(src_smask, dst_smask)
            stats['synthetic_masks'] += 1
    
    print(f"\nTrain stats: {stats}")
    return stats


def organize_val_test(
    split: str,
    fscoco_dir: Path,
    synthetic_dir: Path,
    freehand_mask_dir: Path,
    output_dir: Path,
    dry_run: bool = False
):
    """Organize val or test split (flat structure)."""
    print("\n" + "=" * 60)
    print(f"Organizing {split.upper()} split")
    print("=" * 60)
    
    # Get sample IDs from BOTH freehand and synthetic masks (intersection)
    split_freehand_mask_dir = freehand_mask_dir / split
    split_synthetic_mask_dir = synthetic_dir / split / 'attention_masks'
    
    freehand_ids = set(get_sample_ids_from_masks(split_freehand_mask_dir, sharded=False))
    synthetic_ids = set(get_sample_ids_from_masks(split_synthetic_mask_dir, sharded=False))
    
    # Only include samples that have BOTH freehand and synthetic data
    sample_ids = sorted(freehand_ids & synthetic_ids)
    
    print(f"Found {len(freehand_ids)} samples with freehand masks")
    print(f"Found {len(synthetic_ids)} samples with synthetic masks")
    print(f"Using {len(sample_ids)} samples with BOTH (intersection)")
    
    # Source directories
    fscoco_split = fscoco_dir / split
    synthetic_split = synthetic_dir / split
    
    # Output directory
    out_split = output_dir / split
    
    # Check if val sketches need resizing (224x224 -> 512x512)
    need_resize = False
    if split == 'val':
        test_sketch = list(fscoco_split.glob('sketches/*.png'))
        if test_sketch:
            img = Image.open(test_sketch[0])
            if img.size != (512, 512):
                need_resize = True
                print(f"Val sketches are {img.size}, will resize to (512, 512)")
    
    stats = {'images': 0, 'freehand_sketches': 0, 'synthetic_sketches': 0, 
             'captions': 0, 'freehand_masks': 0, 'synthetic_masks': 0}
    
    for sample_id in tqdm(sample_ids, desc=f"Processing {split}"):
        # 1. Images (from synthetic - already 512x512 center-cropped)
        src_img = synthetic_split / 'images' / f'{sample_id}.jpg'
        dst_img = out_split / 'images' / f'{sample_id}.jpg'
        if src_img.exists():
            if not dry_run:
                copy_file(src_img, dst_img)
            stats['images'] += 1
        
        # 2. Freehand sketches (may need resize for val)
        src_sketch = fscoco_split / 'sketches' / f'{sample_id}.png'
        if not src_sketch.exists():
            src_sketch = fscoco_split / 'sketches' / f'{sample_id}.jpg'
        dst_sketch = out_split / 'sketches' / 'freehand' / f'{sample_id}.png'
        if src_sketch.exists():
            if not dry_run:
                if need_resize:
                    resize_image(src_sketch, dst_sketch, 512)
                else:
                    img = Image.open(src_sketch)
                    dst_sketch.parent.mkdir(parents=True, exist_ok=True)
                    img.save(dst_sketch)
            stats['freehand_sketches'] += 1
        
        # 3. Synthetic sketches
        src_synth = synthetic_split / 'sketches' / f'{sample_id}.png'
        dst_synth = out_split / 'sketches' / 'synthetic' / f'{sample_id}.png'
        if src_synth.exists():
            if not dry_run:
                copy_file(src_synth, dst_synth)
            stats['synthetic_sketches'] += 1
        
        # 4. Captions (check both 'captions' and 'text' folders)
        src_cap = fscoco_split / 'captions' / f'{sample_id}.txt'
        if not src_cap.exists():
            src_cap = fscoco_split / 'text' / f'{sample_id}.txt'
        dst_cap = out_split / 'captions' / f'{sample_id}.txt'
        if src_cap.exists():
            if not dry_run:
                copy_file(src_cap, dst_cap)
            stats['captions'] += 1
        
        # 5. Freehand attention masks
        src_fmask = split_freehand_mask_dir / f'{sample_id}.pkl'
        dst_fmask = out_split / 'attention_masks' / 'freehand' / f'{sample_id}.pkl'
        if src_fmask.exists():
            if not dry_run:
                copy_file(src_fmask, dst_fmask)
            stats['freehand_masks'] += 1
        
        # 6. Synthetic attention masks
        src_smask = split_synthetic_mask_dir / f'{sample_id}.pkl'
        dst_smask = out_split / 'attention_masks' / 'synthetic' / f'{sample_id}.pkl'
        if src_smask.exists():
            if not dry_run:
                copy_file(src_smask, dst_smask)
            stats['synthetic_masks'] += 1
    
    print(f"\n{split.capitalize()} stats: {stats}")
    return stats


def main():
    parser = argparse.ArgumentParser(description='Organize data into unified structure')
    parser.add_argument('--dry-run', action='store_true', 
                       help='Show what would be done without copying files')
    parser.add_argument('--splits', type=str, nargs='+', default=['train', 'val', 'test'],
                       help='Splits to process')
    parser.add_argument('--output-dir', type=str, 
                       default=str(PROJECT_ROOT / 'data' / 'organized'),
                       help='Output directory for organized data')
    args = parser.parse_args()
    
    # Source directories
    fscoco_dir = PROJECT_ROOT / 'fscoco-seg'
    synthetic_dir = PROJECT_ROOT / 'data' / 'synthetic'
    freehand_mask_dir = PROJECT_ROOT / 'data' / 'attention_masks' / 'freehand'
    output_dir = Path(args.output_dir)
    
    print("=" * 60)
    print("DATA ORGANIZATION")
    print("=" * 60)
    print(f"Source fscoco-seg: {fscoco_dir}")
    print(f"Source synthetic: {synthetic_dir}")
    print(f"Source freehand masks: {freehand_mask_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Dry run: {args.dry_run}")
    
    all_stats = {}
    
    if 'train' in args.splits:
        all_stats['train'] = organize_train(
            fscoco_dir, synthetic_dir, freehand_mask_dir, output_dir, args.dry_run
        )
    
    if 'val' in args.splits:
        all_stats['val'] = organize_val_test(
            'val', fscoco_dir, synthetic_dir, freehand_mask_dir, output_dir, args.dry_run
        )
    
    if 'test' in args.splits:
        all_stats['test'] = organize_test(
            'test', fscoco_dir, synthetic_dir, freehand_mask_dir, output_dir, args.dry_run
        )
    
    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for split, stats in all_stats.items():
        print(f"\n{split.upper()}:")
        for key, value in stats.items():
            print(f"  {key}: {value}")
    
    if args.dry_run:
        print("\n[DRY RUN] No files were actually copied.")
        print("Run without --dry-run to perform the actual organization.")
    else:
        print(f"\nData organized successfully in: {output_dir}")


def organize_test(
    split: str,
    fscoco_dir: Path,
    synthetic_dir: Path,
    freehand_mask_dir: Path,
    output_dir: Path,
    dry_run: bool = False
):
    """Wrapper for organize_val_test for test split."""
    return organize_val_test(split, fscoco_dir, synthetic_dir, freehand_mask_dir, output_dir, dry_run)


if __name__ == '__main__':
    main()
