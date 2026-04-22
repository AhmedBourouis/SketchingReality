"""
Models module for SketchingReality.

This module contains all neural network models used in the SketchingReality pipeline:
- Semantic Sketch Encoder: Extracts semantic features from freehand sketches
- Modulation Network: Refines noise predictions using sketch features
"""

from .sketch_encoder import (
    SemanticSketchEncoder,
    create_sketch_encoder,
    resolve_sketch_encoder_checkpoint_path,
    ObjectExtractor,
    COMMON_NOUNS,
    PLURAL_MAPPINGS,
)

from .modulation_network import (
    ModulationNetwork,
    create_modulation_network,
    DoubleConv,
    SinusoidalPosEmb,
)

__all__ = [
    # Sketch Encoder
    'SemanticSketchEncoder',
    'create_sketch_encoder',
    'resolve_sketch_encoder_checkpoint_path',
    'ObjectExtractor',
    'COMMON_NOUNS',
    'PLURAL_MAPPINGS',
    # Modulation Network
    'ModulationNetwork',
    'create_modulation_network',
    'DoubleConv',
    'SinusoidalPosEmb',
]
