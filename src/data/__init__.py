"""
Data loading utilities for SketchingReality training.

This module provides:
- SketchRealityDataset: Main training dataset with 50/50 freehand/synthetic mixing
- SketchRealityEvalDataset: Evaluation dataset (freehand only)
- BalancedBatchSampler: Sampler for strict 50/50 batch composition
- create_dataloader: Factory function for creating DataLoaders
- collate_fn: Custom collate function for variable-sized attention masks
"""

from .dataset import (
    SketchRealityDataset,
    SketchRealityEvalDataset,
    BalancedBatchSampler,
    create_dataloader,
    collate_fn,
    visualize_sample,
)

__all__ = [
    'SketchRealityDataset',
    'SketchRealityEvalDataset',
    'BalancedBatchSampler',
    'create_dataloader',
    'collate_fn',
    'visualize_sample',
]