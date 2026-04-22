"""
SketchingReality source package.

This package contains:
- data: Dataset classes for loading training/evaluation data
- models: Neural network modules (sketch encoder, modulation network)
- losses: Loss functions (attention supervision loss)
- training: Training pipeline
"""

from .data import (
    SketchRealityDataset,
    SketchRealityEvalDataset,
    create_dataloader,
)

from .models import (
    SemanticSketchEncoder,
    create_sketch_encoder,
    ModulationNetwork,
    create_modulation_network,
)

from .losses import (
    AttentionSupervisionLoss,
    CrossAttentionExtractor,
    CrossAttentionExtractorV2,
)

__all__ = [
    # Data
    'SketchRealityDataset',
    'SketchRealityEvalDataset',
    'create_dataloader',
    # Models
    'SemanticSketchEncoder',
    'create_sketch_encoder',
    'ModulationNetwork', 
    'create_modulation_network',
    # Losses
    'AttentionSupervisionLoss',
    'CrossAttentionExtractor',
    'CrossAttentionExtractorV2',
]
