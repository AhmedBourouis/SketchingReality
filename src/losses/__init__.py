"""
Loss functions for SketchingReality.

This module contains all loss functions used in training:
- AttentionSupervisionLoss: Aligns cross-attention maps with ground-truth regions
- CrossAttentionExtractor: Extracts cross-attention maps from SD U-Net
- CrossAttentionExtractorV2: Alternative extractor using attention processor replacement
"""

from .attention_loss import (
    AttentionSupervisionLoss,
    CrossAttentionExtractor,
    CrossAttentionExtractorV2,
    StoringAttnProcessor,
    create_attention_extractor,
)

__all__ = [
    'AttentionSupervisionLoss',
    'CrossAttentionExtractor',
    'CrossAttentionExtractorV2',
    'StoringAttnProcessor',
    'create_attention_extractor',
]
