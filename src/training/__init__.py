"""
Training module for SketchingReality.

This module provides the training pipeline including:
- SketchingRealityTrainer: Main trainer class
- TrainingConfig: Configuration dataclass
"""

from .trainer import SketchingRealityTrainer, TrainingConfig

__all__ = [
    'SketchingRealityTrainer',
    'TrainingConfig',
]
