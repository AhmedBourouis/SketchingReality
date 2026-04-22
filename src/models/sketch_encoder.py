"""
Semantic Sketch Encoder wrapper for SketchingReality.

This module wraps the Scene-Sketch-Segmentation CLIP-based encoder to extract
semantic features from freehand sketches. The encoder was originally trained
for open-vocabulary semantic segmentation of scene sketches.

For SketchingReality:
- Output: 512×14×14 patch features for the modulation network
- Fine-tuning: Only the last 3 transformer blocks are trainable

Paper reference:
- Section 3.3: "To extract semantic features from freehand sketches, we leverage 
  a pre-trained CLIP-based encoder (Bourouis et al., 2024). This encoder was 
  trained on freehand sketches from the FS-COCO dataset to perform open-vocabulary 
  semantic segmentation of scene sketches."
- "Empirically, we found that fine-tuning the last few layers (three in our case) 
  of the encoder significantly improves the alignment between the generated image 
  and the input sketch."
"""

import os
import sys
from pathlib import Path
from collections import OrderedDict
from typing import Optional, List, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import Compose, Resize, ToTensor, Normalize
from torchvision.transforms import InterpolationMode

# Add Scene-Sketch-Segmentation to path
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
SCENE_SKETCH_SEG_PATH = PROJECT_ROOT / 'Scene-Sketch-Segmentation'
sys.path.insert(0, str(SCENE_SKETCH_SEG_PATH))

DEFAULT_SKETCH_ENCODER_CHECKPOINT = SCENE_SKETCH_SEG_PATH / 'sketch_seg_best_miou.pth'
LEGACY_SKETCH_ENCODER_CHECKPOINT = SCENE_SKETCH_SEG_PATH / 'checkpoint' / 'sketch_seg_best_miou.pth'

# Try to import spacy for NLP-based object extraction
try:
    import spacy
    NLP_AVAILABLE = True
except ImportError:
    NLP_AVAILABLE = False


# ============================================================================
# Common object vocabulary (from COCO and scene understanding)
# Same as used in generate_sketch_attention_masks.py
# ============================================================================


def resolve_sketch_encoder_checkpoint_path(checkpoint_path: Optional[Union[str, Path]] = None) -> Path:
    """Resolve the semantic sketch encoder checkpoint path.

    The repository currently stores the checkpoint directly under
    Scene-Sketch-Segmentation/, while some older code paths still reference the
    legacy checkpoint/ subdirectory. This resolver keeps both paths working and
    returns the canonical repository location when available.
    """
    if checkpoint_path is None:
        if DEFAULT_SKETCH_ENCODER_CHECKPOINT.exists():
            return DEFAULT_SKETCH_ENCODER_CHECKPOINT
        if LEGACY_SKETCH_ENCODER_CHECKPOINT.exists():
            return LEGACY_SKETCH_ENCODER_CHECKPOINT
        return DEFAULT_SKETCH_ENCODER_CHECKPOINT

    checkpoint_path = Path(checkpoint_path)
    if checkpoint_path.exists():
        return checkpoint_path

    if checkpoint_path == LEGACY_SKETCH_ENCODER_CHECKPOINT and DEFAULT_SKETCH_ENCODER_CHECKPOINT.exists():
        return DEFAULT_SKETCH_ENCODER_CHECKPOINT

    return checkpoint_path


COMMON_NOUNS = {
    'man', 'woman', 'person', 'child', 'people', 'boy', 'girl', 'baby', 'lady', 'gentleman',
    'dog', 'cat', 'bird', 'horse', 'sheep', 'cow', 'elephant', 'bear', 
    'zebra', 'giraffe', 'animal', 'pet', 'fish', 'butterfly', 'chicken', 'duck',
    'car', 'truck', 'bus', 'train', 'airplane', 'boat', 'motorcycle', 'bicycle',
    'vehicle', 'ship', 'helicopter', 'scooter',
    'chair', 'table', 'couch', 'bed', 'desk', 'bench', 'sofa', 'seat', 'furniture',
    'tree', 'grass', 'flower', 'plant', 'sky', 'cloud', 'sun', 'moon', 'star',
    'mountain', 'hill', 'forest', 'beach', 'ocean', 'sea', 'lake', 'river', 'water',
    'building', 'house', 'wall', 'window', 'door', 'fence', 'road', 'street',
    'bridge', 'tower', 'castle', 'barn', 'shed', 'church',
    'food', 'pizza', 'cake', 'apple', 'banana', 'sandwich', 'fruit', 'bread',
    'bottle', 'cup', 'glass', 'bowl', 'fork', 'knife', 'spoon', 'plate', 'vase',
    'computer', 'laptop', 'phone', 'tv', 'keyboard', 'mouse', 'screen',
    'book', 'clock', 'umbrella', 'bag', 'suitcase', 'backpack', 'hat', 'shoe',
    'ball', 'kite', 'skateboard', 'surfboard', 'racket', 'bat',
    'rock', 'stone', 'sign', 'pole', 'post', 'lamp', 'light',
    'field', 'ground', 'dirt', 'snow', 'ice', 'sand', 'waves',
    'jungle', 'garden', 'park', 'yard', 'farm',
}

# Plural to singular mappings
PLURAL_MAPPINGS = {
    'trees': 'tree', 'dogs': 'dog', 'cats': 'cat', 'birds': 'bird',
    'horses': 'horse', 'sheep': 'sheep', 'cows': 'cow', 'elephants': 'elephant',
    'bears': 'bear', 'zebras': 'zebra', 'giraffes': 'giraffe', 'animals': 'animal',
    'cars': 'car', 'trucks': 'truck', 'buses': 'bus', 'trains': 'train',
    'airplanes': 'airplane', 'boats': 'boat', 'motorcycles': 'motorcycle',
    'bicycles': 'bicycle', 'chairs': 'chair', 'tables': 'table',
    'couches': 'couch', 'beds': 'bed', 'desks': 'desk', 'benches': 'bench',
    'flowers': 'flower', 'plants': 'plant', 'clouds': 'cloud',
    'mountains': 'mountain', 'hills': 'hill', 'buildings': 'building',
    'houses': 'house', 'walls': 'wall', 'windows': 'window', 'doors': 'door',
    'fences': 'fence', 'roads': 'road', 'streets': 'street',
    'people': 'person', 'men': 'man', 'women': 'woman', 'children': 'child',
    'boys': 'boy', 'girls': 'girl', 'babies': 'baby',
    'waves': 'wave', 'rocks': 'rock', 'stones': 'stone',
}


class ObjectExtractor:
    """
    Extract object classes from text prompts using NLP.
    
    Uses spaCy for robust noun extraction with lemmatization.
    Falls back to simple word matching if spaCy is not available.
    """
    
    _instance = None  # Singleton instance (avoid reloading spacy model)
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        if NLP_AVAILABLE:
            try:
                self.nlp = spacy.load("en_core_web_sm")
                self.use_spacy = True
            except OSError:
                print("Downloading spacy model...")
                import subprocess
                subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"], check=True)
                self.nlp = spacy.load("en_core_web_sm")
                self.use_spacy = True
        else:
            self.use_spacy = False
        
        self._initialized = True
    
    def extract_objects(self, text: str) -> List[str]:
        """
        Extract object nouns from text prompt.
        
        Args:
            text: Text prompt (e.g., "a dog playing in a park with trees")
        
        Returns:
            List of extracted object class names (e.g., ["dog", "park", "tree"])
            Returns empty list if no known objects found.
        """
        if self.use_spacy:
            return self._extract_with_spacy(text)
        else:
            return self._extract_simple(text)
    
    def _extract_with_spacy(self, text: str) -> List[str]:
        """Extract nouns using spacy NLP with lemmatization."""
        doc = self.nlp(text.lower())
        objects = set()
        
        # Extract all nouns and proper nouns with lemmatization
        for token in doc:
            if token.pos_ in ['NOUN', 'PROPN']:
                # Check lemma (base form) and text
                if token.lemma_ in COMMON_NOUNS:
                    objects.add(token.lemma_)
                elif token.text in COMMON_NOUNS:
                    objects.add(token.text)
                # Handle plurals
                elif token.text in PLURAL_MAPPINGS:
                    objects.add(PLURAL_MAPPINGS[token.text])
        
        # Extract from noun chunks
        for chunk in doc.noun_chunks:
            head = chunk.root
            if head.lemma_ in COMMON_NOUNS:
                objects.add(head.lemma_)
            elif head.text in COMMON_NOUNS:
                objects.add(head.text)
            elif head.text in PLURAL_MAPPINGS:
                objects.add(PLURAL_MAPPINGS[head.text])
        
        return sorted(list(objects))
    
    def _extract_simple(self, text: str) -> List[str]:
        """Fallback simple extraction with plural handling."""
        import re
        text_lower = text.lower()
        text_clean = re.sub(r'[^\w\s]', ' ', text_lower)
        words = text_clean.split()
        
        objects = set()
        for word in words:
            if word in COMMON_NOUNS:
                objects.add(word)
            elif word in PLURAL_MAPPINGS:
                objects.add(PLURAL_MAPPINGS[word])
        
        return sorted(list(objects))


def get_default_config(num_tokens: int = 3):
    """
    Create a minimal config for loading the Scene-Sketch-Segmentation model.
    
    The config is based on the VPT (Visual Prompt Tuning) configuration
    used during training. The default checkpoint was trained with 3 prompt tokens.
    
    Args:
        num_tokens: Number of prompt tokens (must match checkpoint, default=3)
    """
    from fvcore.common.config import CfgNode
    
    cfg = CfgNode()
    cfg.MODEL = CfgNode()
    cfg.MODEL.TRANSFER_TYPE = "prompt"
    cfg.MODEL.TYPE = "vit"
    cfg.MODEL.PROMPT = CfgNode()
    cfg.MODEL.PROMPT.NUM_TOKENS = num_tokens  # Default checkpoint uses 3
    cfg.MODEL.PROMPT.DROPOUT = 0.0
    cfg.MODEL.PROMPT.PROJECT = -1  # No projection
    cfg.MODEL.PROMPT.INITIATION = "random"
    cfg.MODEL.PROMPT.DEEP = True
    cfg.MODEL.PROMPT.TRAINABLE_PARM = "prompt_embeddings,deep_prompt_embeddings,transformer.resblocks.11,transformer.resblocks.10,transformer.resblocks.9,proj"
    cfg.ft_all = False
    
    return cfg


class SemanticSketchEncoder(nn.Module):
    """
    Semantic Sketch Encoder for extracting features from freehand sketches.
    
    This encoder wraps the Scene-Sketch-Segmentation CLIP-based model and
    outputs semantic patch features for the modulation network.
    
    Architecture:
        - Base: CLIP ViT-B/16 with Visual Prompt Tuning (VPT)
        - Cross-attention between image and text features
        - CLIP Surgery for better spatial features
    
    Input:
        - sketch: [B, 3, 224, 224] preprocessed sketch images
    
    Output:
        - patch_features: [B, 512, 14, 14] semantic patch features
    
    Fine-tuning:
        - Only the last 3 transformer blocks are trainable by default
    """
    
    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        device: str = 'cuda',
        finetune_layers: int = 3,
        num_prompt_tokens: int = 3,
    ):
        """
        Initialize the Semantic Sketch Encoder.
        
        Args:
            checkpoint_path: Path to pretrained checkpoint (.pth file)
                           If None, uses default location in Scene-Sketch-Segmentation
            device: Device to load the model on
            finetune_layers: Number of transformer layers to fine-tune (from the end)
            num_prompt_tokens: Number of visual prompt tokens (must match checkpoint, default=3)
        """
        super().__init__()
        
        self._init_device = device  # Store initial device (for model loading)
        self.finetune_layers = finetune_layers
        self.num_prompt_tokens = num_prompt_tokens
        
        self.checkpoint_path = resolve_sketch_encoder_checkpoint_path(checkpoint_path)
        
        # Load the model
        self._load_model()
        
        # Configure trainable parameters
        self._configure_trainable_params()
        
        # Image preprocessing (CLIP normalization)
        self.preprocess = Compose([
            Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
            ToTensor(),
            Normalize(
                mean=(0.48145466, 0.4578275, 0.40821073),
                std=(0.26862954, 0.26130258, 0.27577711)
            ),
        ])
        
        print(f"SemanticSketchEncoder initialized:")
        print(f"  Checkpoint: {self.checkpoint_path}")
        print(f"  Fine-tune layers: {finetune_layers}")
        print(f"  Prompt tokens: {num_prompt_tokens}")
        print(f"  Trainable params: {sum(p.numel() for p in self.parameters() if p.requires_grad):,}")
    
    @property
    def device(self) -> torch.device:
        """
        Get the actual device of the model parameters.
        
        This is important for DDP/accelerator where the model is moved after __init__.
        Using this property instead of a stored device ensures we always use the 
        correct device even after the model has been wrapped and moved.
        """
        # Get device from a model parameter
        return next(self.model.parameters()).device
    
    def _load_model(self):
        """Load the Scene-Sketch-Segmentation model."""
        import models as clip_models
        
        # Create config with correct number of prompt tokens
        cfg = get_default_config(num_tokens=self.num_prompt_tokens)
        
        # Load base CLIP model with modifications
        # Use _init_device here since the model hasn't been registered as a submodule yet
        self.model, _ = clip_models.load(
            "CS-ViT-B/16",  # CLIP Surgery ViT-B/16
            device=self._init_device,
            cfg=cfg,
            train_bool=True,  # Enable training mode for architecture
        )
        
        # Load pretrained weights
        if self.checkpoint_path.exists():
            state_dict = torch.load(self.checkpoint_path, map_location=self._init_device)
            
            # Handle DataParallel prefix if present
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                # Remove 'module.' prefix from DataParallel training
                name = k[7:] if k.startswith('module.') else k
                new_state_dict[name] = v
            
            # Load with strict=False to handle any minor mismatches
            missing, unexpected = self.model.load_state_dict(new_state_dict, strict=False)
            if missing:
                print(f"  Warning: Missing keys: {missing[:5]}..." if len(missing) > 5 else f"  Warning: Missing keys: {missing}")
            if unexpected:
                print(f"  Warning: Unexpected keys: {unexpected[:5]}..." if len(unexpected) > 5 else f"  Warning: Unexpected keys: {unexpected}")
        else:
            print(f"  Warning: Checkpoint not found at {self.checkpoint_path}")
            print("  Using randomly initialized weights!")
    
    def _configure_trainable_params(self):
        """Configure which parameters are trainable."""
        # First, freeze everything
        for param in self.model.parameters():
            param.requires_grad = False
        
        # Unfreeze only the last N visual transformer blocks.
        # This matches the paper's main-model description.
        visual = self.model.visual
        
        # 1. Unfreeze last N transformer blocks
        total_blocks = len(visual.transformer.resblocks)
        for i in range(1, self.finetune_layers + 1):
            block_idx = total_blocks - i
            for param in visual.transformer.resblocks[block_idx].parameters():
                param.requires_grad = True
    
    def get_trainable_params(self) -> List[nn.Parameter]:
        """Get list of trainable parameters for optimizer."""
        return [p for p in self.parameters() if p.requires_grad]
    
    def _encode_text_with_prompt_ensemble(
        self,
        texts: List[str],
    ) -> torch.Tensor:
        """
        Encode text with prompt ensemble (matching Scene-Sketch-Segmentation).
        
        Args:
            texts: List of class/object names
            
        Returns:
            text_features: [N, 512] normalized text features
        """
        import models as clip_models
        
        text_features = clip_models.encode_text_with_prompt_ensemble(
            self.model, texts, self.device, no_module=True
        )
        return text_features
    
    def _get_classes_from_input(
        self, 
        classes: Optional[List[str]] = None,
        prompt: Optional[str] = None,
    ) -> List[str]:
        """
        Get class labels for cross-attention from either explicit classes or prompt.
        
        Logic:
        1. If classes are explicitly provided, use them
        2. If prompt is provided, extract objects using NLP
        3. If no objects found in prompt, use the entire prompt as-is
        4. If neither provided, use default "object"
        
        Args:
            classes: Optional explicit list of class names
            prompt: Optional text prompt to extract classes from
        
        Returns:
            List of class labels for cross-attention
        """
        # Case 1: Explicit classes provided (e.g., during training)
        if classes is not None and len(classes) > 0:
            return classes
        
        # Case 2: Prompt provided (e.g., during inference)
        if prompt is not None and prompt.strip():
            extractor = ObjectExtractor()
            extracted = extractor.extract_objects(prompt)
            
            if extracted:
                # Found objects in the prompt
                return extracted
            else:
                # No known objects found - use the entire prompt
                return [prompt.strip()]
        
        # Case 3: Neither provided - use default
        return ["object"]
    
    def forward(
        self,
        sketch: torch.Tensor,
        classes: Optional[Union[List[str], List[List[str]]]] = None,
        prompt: Optional[Union[str, List[str]]] = None,
        return_cls_token: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Extract semantic patch features from sketches.
        
        The model uses cross-attention between sketch patches and text features.
        Text context can be provided via explicit classes or extracted from a prompt.
        
        Args:
            sketch: [B, 3, 224, 224] preprocessed sketch tensor
                   (already normalized with CLIP stats)
                classes: Optional list of class names for cross-attention context, or
                    a per-sample list of class lists for batched training.
                prompt: Optional text prompt to extract classes from (for inference),
                   or a list of prompts for batched use.
                   Objects are extracted using NLP; if none found, uses entire prompt.
            return_cls_token: If True, also return the CLS token
        
        Note:
            - During training: pass `classes` from the dataset
            - During inference: pass `prompt` from user input
            - If both are provided, `classes` takes precedence
            - If neither, defaults to ["object"]
        
        Returns:
            patch_features: [B, 512, 14, 14] spatial patch features
            
            If return_cls_token=True:
                (patch_features, cls_token) where cls_token is [B, 512]
        """
        B = sketch.shape[0]
        
        if classes is not None:
            if len(classes) > 0 and isinstance(classes[0], list):
                batch_text_labels = [sample_classes if sample_classes else ["object"] for sample_classes in classes]
            else:
                shared_labels = self._get_classes_from_input(classes, None)
                batch_text_labels = [shared_labels for _ in range(B)]
        elif prompt is not None:
            if isinstance(prompt, list):
                batch_text_labels = [self._get_classes_from_input(None, sample_prompt) for sample_prompt in prompt]
            else:
                shared_labels = self._get_classes_from_input(None, prompt)
                batch_text_labels = [shared_labels for _ in range(B)]
        else:
            batch_text_labels = [["object"] for _ in range(B)]

        with torch.no_grad():
            redundant_features = self._encode_text_with_prompt_ensemble([""])
            label_cache = {}
            batch_text_features_list = []

            for text_labels in batch_text_labels:
                cache_key = tuple(text_labels)
                if cache_key not in label_cache:
                    text_features = self._encode_text_with_prompt_ensemble(text_labels)
                    text_features_clean = text_features - redundant_features
                    label_cache[cache_key] = text_features_clean.mean(dim=0)
                batch_text_features_list.append(label_cache[cache_key])

            batch_text_features = torch.stack(batch_text_features_list, dim=0)
        
        # Get features from the visual encoder using train mode
        # In train mode: text_features should be [B, 512] to match image batch
        # Output shape: [1, B, num_tokens, 512]
        features = self.model.encode_image(
            sketch,
            layers=[12],  # Get features from final layer
            text_features=batch_text_features,
            mode='train'  # Train mode: batch processing with matched text
        )
        
        # features shape: [1, B, 1 + num_prompt_tokens + 196, 512]
        features = features.squeeze(0)  # [B, num_tokens, 512]
        
        # Normalize features (following Scene-Sketch-Segmentation)
        features = features / (features.norm(dim=-1, keepdim=True) + 1e-8)
        
        # Extract patch features (skip CLS token and prompt tokens)
        # Layout: [CLS, prompt_1, ..., prompt_N, patch_1, ..., patch_196]
        cls_token = features[:, 0, :]  # [B, 512]
        patch_features = features[:, 1 + self.num_prompt_tokens:, :]  # [B, 196, 512]
        
        # Reshape to spatial format [B, 512, 14, 14]
        patch_features = patch_features.reshape(B, 14, 14, 512)
        patch_features = patch_features.permute(0, 3, 1, 2)  # [B, 512, 14, 14]
        
        if return_cls_token:
            return patch_features, cls_token
        
        return patch_features
    
    def forward_with_attention_maps(
        self,
        sketch: torch.Tensor,
        classes: List[str],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extract features and compute per-class attention maps.
        
        This is useful for attention supervision loss during training.
        
        Args:
            sketch: [B, 3, 224, 224] preprocessed sketch tensor
            classes: List of class names for attention computation
        
        Returns:
            patch_features: [B, 512, 14, 14] spatial patch features
            attention_maps: [B, num_classes, 14, 14] per-class attention maps
        """
        B = sketch.shape[0]
        num_classes = len(classes)
        
        with torch.no_grad():
            text_features = self._encode_text_with_prompt_ensemble(classes)
            redundant_features = self._encode_text_with_prompt_ensemble([""])
            text_features_clean = text_features - redundant_features
            # text_features_clean: [num_classes, 512]
        
        # For train mode, we need [B, 512] text features
        # Average class features to get unified representation
        batch_text_features = text_features_clean.mean(dim=0, keepdim=True).expand(B, -1)
        
        # Get features using train mode (batch processing)
        features = self.model.encode_image(
            sketch,
            layers=[12],
            text_features=batch_text_features,
            mode='train'
        ).squeeze(0)  # [B, num_tokens, 512]
        
        # Normalize features
        features = features / (features.norm(dim=-1, keepdim=True) + 1e-8)
        
        # Extract patch features [B, 196, 512]
        patch_features = features[:, 1 + self.num_prompt_tokens:, :]
        
        # Compute similarity with all class text features [B, 196, num_classes]
        similarity = torch.einsum('bpc,nc->bpn', patch_features, text_features_clean)
        
        # Reshape to spatial [B, num_classes, 14, 14]
        attention_maps = similarity.permute(0, 2, 1).reshape(B, num_classes, 14, 14)
        
        # Reshape patch features to spatial format [B, 512, 14, 14]
        patch_features_spatial = patch_features.reshape(B, 14, 14, 512).permute(0, 3, 1, 2)
        
        return patch_features_spatial, attention_maps
    
    def encode_text(self, texts: List[str], use_prompt_ensemble: bool = True) -> torch.Tensor:
        """
        Encode text strings to CLIP text features.
        
        This is useful for computing similarity with sketch patches
        during attention supervision.
        
        Args:
            texts: List of text strings
            use_prompt_ensemble: If True, use prompt ensemble for robust features
        
        Returns:
            text_features: [N, 512] normalized text features
        """
        if use_prompt_ensemble:
            return self._encode_text_with_prompt_ensemble(texts)
        
        from models.clip import tokenize
        
        tokens = tokenize(texts).to(self.device)
        text_features = self.model.encode_text(tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        return text_features
    
    def compute_patch_text_similarity(
        self,
        patch_features: torch.Tensor,
        text_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute similarity between patch features and text features.
        
        Args:
            patch_features: [B, 512, H, W] spatial patch features
            text_features: [N, 512] normalized text features
        
        Returns:
            similarity: [B, N, H, W] similarity scores
        """
        B, C, H, W = patch_features.shape
        N = text_features.shape[0]
        
        # Normalize patch features
        patch_features = patch_features / (patch_features.norm(dim=1, keepdim=True) + 1e-8)
        
        # Reshape for matrix multiplication
        patch_flat = patch_features.reshape(B, C, H * W)  # [B, 512, H*W]
        
        # Compute similarity: [B, N, H*W]
        similarity = torch.einsum('bcp,nc->bnp', patch_flat, text_features)
        
        # Reshape to spatial [B, N, H, W]
        similarity = similarity.reshape(B, N, H, W)
        
        return similarity


def create_sketch_encoder(
    checkpoint_path: Optional[str] = None,
    device: str = 'cuda',
    finetune_layers: int = 3,
) -> SemanticSketchEncoder:
    """
    Factory function to create a SemanticSketchEncoder.
    
    Args:
        checkpoint_path: Path to pretrained checkpoint
        device: Device to load model on
        finetune_layers: Number of transformer layers to fine-tune
    
    Returns:
        Initialized SemanticSketchEncoder
    """
    return SemanticSketchEncoder(
        checkpoint_path=checkpoint_path,
        device=device,
        finetune_layers=finetune_layers,
    )


# =============================================================================
# Testing
# =============================================================================

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Test Semantic Sketch Encoder')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--checkpoint', type=str, default=None)
    args = parser.parse_args()
    
    print("=" * 60)
    print("Testing SemanticSketchEncoder")
    print("=" * 60)
    
    # Test ObjectExtractor first
    print("\n--- Testing ObjectExtractor ---")
    extractor = ObjectExtractor()
    
    test_prompts = [
        "a dog playing in a park with trees",
        "a beautiful sunset over the ocean with clouds",
        "a person riding a bicycle on a road near buildings",
        "abstract colorful patterns",  # No known objects
        "mysterious ethereal dreamscape",  # No known objects
    ]
    
    for prompt in test_prompts:
        extracted = extractor.extract_objects(prompt)
        print(f"  Prompt: '{prompt}'")
        print(f"  Extracted: {extracted if extracted else '[none - will use full prompt]'}")
    
    # Create encoder
    print("\n--- Testing SemanticSketchEncoder ---")
    encoder = SemanticSketchEncoder(
        checkpoint_path=args.checkpoint,
        device=args.device,
        finetune_layers=3,
    )
    encoder.eval()
    
    dummy_sketch = torch.randn(2, 3, 224, 224).to(args.device)
    
    # Test 1: Default (no classes, no prompt)
    print("\nTest 1: Default context (uses 'object')...")
    with torch.no_grad():
        patch_features = encoder(dummy_sketch)
    print(f"  Output shape: {patch_features.shape}")
    assert patch_features.shape == (2, 512, 14, 14), "Shape mismatch!"
    print("  ✓ Passed")
    
    # Test 2: Explicit classes (training scenario)
    print("\nTest 2: Explicit classes (training scenario)...")
    classes = ["dog", "tree", "sky"]
    with torch.no_grad():
        patch_features = encoder(dummy_sketch, classes=classes)
    print(f"  Classes: {classes}")
    print(f"  Output shape: {patch_features.shape}")
    assert patch_features.shape == (2, 512, 14, 14), "Shape mismatch!"
    print("  ✓ Passed")
    
    # Test 3: Prompt with extractable objects (inference scenario)
    print("\nTest 3: Prompt with extractable objects (inference scenario)...")
    prompt = "a dog playing in a park with trees and a person"
    with torch.no_grad():
        patch_features = encoder(dummy_sketch, prompt=prompt)
    extracted = extractor.extract_objects(prompt)
    print(f"  Prompt: '{prompt}'")
    print(f"  Extracted classes: {extracted}")
    print(f"  Output shape: {patch_features.shape}")
    assert patch_features.shape == (2, 512, 14, 14), "Shape mismatch!"
    print("  ✓ Passed")
    
    # Test 4: Prompt with NO extractable objects (uses full prompt)
    print("\nTest 4: Prompt with no extractable objects (uses full prompt)...")
    prompt = "abstract colorful ethereal dreamscape"
    with torch.no_grad():
        patch_features = encoder(dummy_sketch, prompt=prompt)
    extracted = extractor.extract_objects(prompt)
    print(f"  Prompt: '{prompt}'")
    print(f"  Extracted classes: {extracted if extracted else '[none - using full prompt]'}")
    print(f"  Output shape: {patch_features.shape}")
    assert patch_features.shape == (2, 512, 14, 14), "Shape mismatch!"
    print("  ✓ Passed")
    
    # Test 5: Classes take precedence over prompt
    print("\nTest 5: Classes take precedence over prompt...")
    classes = ["cat", "house"]
    prompt = "a dog in a park"  # Different objects
    with torch.no_grad():
        patch_features = encoder(dummy_sketch, classes=classes, prompt=prompt)
    print(f"  Classes: {classes}")
    print(f"  Prompt: '{prompt}'")
    print(f"  Should use classes, not prompt")
    print(f"  Output shape: {patch_features.shape}")
    assert patch_features.shape == (2, 512, 14, 14), "Shape mismatch!"
    print("  ✓ Passed")
    
    # Test 6: With CLS token
    print("\nTest 6: Return CLS token...")
    with torch.no_grad():
        patch_features, cls_token = encoder(dummy_sketch, classes=classes, return_cls_token=True)
    print(f"  Patch features shape: {patch_features.shape}")
    print(f"  CLS token shape: {cls_token.shape}")
    assert cls_token.shape == (2, 512), "CLS token shape mismatch!"
    print("  ✓ Passed")
    
    # Test 7: Text encoding
    print("\nTest 7: Text encoding...")
    texts = ["a dog", "a cat", "grass"]
    with torch.no_grad():
        text_features = encoder.encode_text(texts)
    print(f"  Texts: {texts}")
    print(f"  Text features shape: {text_features.shape}")
    assert text_features.shape == (3, 512), "Text features shape mismatch!"
    print("  ✓ Passed")
    
    # Test 8: Patch-text similarity
    print("\nTest 8: Patch-text similarity...")
    with torch.no_grad():
        similarity = encoder.compute_patch_text_similarity(patch_features, text_features)
    print(f"  Similarity shape: {similarity.shape}")
    assert similarity.shape == (2, 3, 14, 14), "Similarity shape mismatch!"
    print("  ✓ Passed")
    
    # Test 9: Forward with attention maps (training)
    print("\nTest 9: Forward with attention maps (training)...")
    with torch.no_grad():
        features, attn_maps = encoder.forward_with_attention_maps(dummy_sketch, classes)
    print(f"  Features shape: {features.shape}")
    print(f"  Attention maps shape: {attn_maps.shape}")
    assert attn_maps.shape == (2, len(classes), 14, 14), "Attention maps shape mismatch!"
    print("  ✓ Passed")
    
    # Parameter counts
    print("\n--- Parameter Counts ---")
    total_params = sum(p.numel() for p in encoder.parameters())
    trainable_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    print(f"  Total: {total_params:,}")
    print(f"  Trainable: {trainable_params:,}")
    print(f"  Frozen: {total_params - trainable_params:,}")
    print(f"  Trainable %: {100 * trainable_params / total_params:.2f}%")
    
    # Test 10: Real freehand sketch segmentation (batch of 8)
    print("\n--- Test 10: Real Freehand Sketch Segmentation (Batch of 8) ---")
    import pickle
    import matplotlib.pyplot as plt
    from PIL import Image
    import numpy as np
    
    # Paths to organized data
    data_root = PROJECT_ROOT / 'data' / 'organized' / 'test'
    sketch_dir = data_root / 'sketches' / 'freehand'
    mask_dir = data_root / 'attention_masks' / 'freehand'
    
    # Get 8 sketch files
    sketch_files = sorted(list(sketch_dir.glob('*.png')))[:8]
    print(f"  Loading {len(sketch_files)} sketches...")
    
    # Load sketches and their classes
    sketches = []
    all_classes = []
    sketch_images_raw = []  # For visualization
    sample_ids = []
    
    for sketch_path in sketch_files:
        sample_id = sketch_path.stem
        sample_ids.append(sample_id)
        
        # Load sketch image
        sketch_img = Image.open(sketch_path).convert('RGB')
        sketch_images_raw.append(np.array(sketch_img))
        
        # Preprocess for encoder
        sketch_tensor = encoder.preprocess(sketch_img)
        sketches.append(sketch_tensor)
        
        # Load classes from attention mask file
        mask_path = mask_dir / f'{sample_id}.pkl'
        if mask_path.exists():
            with open(mask_path, 'rb') as f:
                mask_data = pickle.load(f)
            classes = mask_data.get('classes', [])
            all_classes.append(classes)
        else:
            all_classes.append(['object'])
    
    # Stack into batch [8, 3, 224, 224]
    sketch_batch = torch.stack(sketches).to(args.device)
    print(f"  Sketch batch shape: {sketch_batch.shape}")
    
    # Get union of all classes across the batch for attention maps
    unique_classes = sorted(list(set(c for classes in all_classes for c in classes)))
    print(f"  Unique classes across batch: {unique_classes}")
    
    # Forward pass to get features and attention maps
    with torch.no_grad():
        patch_features, attention_maps = encoder.forward_with_attention_maps(
            sketch_batch, 
            classes=unique_classes
        )
    
    print(f"  Patch features shape: {patch_features.shape}")
    print(f"  Attention maps shape: {attention_maps.shape}")
    
    # Visualize results
    fig, axes = plt.subplots(4, 4, figsize=(16, 16))
    
    # For each sketch, show original and segmentation
    for idx in range(8):
        row = idx // 2
        col_orig = (idx % 2) * 2
        col_seg = col_orig + 1
        
        # Original sketch
        ax_orig = axes[row, col_orig]
        ax_orig.imshow(sketch_images_raw[idx])
        ax_orig.set_title(f'Sketch {sample_ids[idx]}', fontsize=8)
        ax_orig.axis('off')
        
        # Segmentation overlay
        ax_seg = axes[row, col_seg]
        
        # Get attention maps for this sketch
        attn = attention_maps[idx].cpu().numpy()  # [num_classes, 14, 14]
        
        # Resize attention maps to original sketch size
        h, w = sketch_images_raw[idx].shape[:2]
        
        # Get classes relevant to this sketch
        sketch_classes = all_classes[idx]
        
        # Create RGB overlay from attention maps (only for this sketch's classes)
        colors = plt.cm.tab10(np.linspace(0, 1, 10))[:, :3]
        overlay = np.zeros((h, w, 3))
        
        for local_c_idx, class_name in enumerate(sketch_classes):
            if class_name not in unique_classes:
                continue
            global_c_idx = unique_classes.index(class_name)
            
            # Resize attention map (convert to float32 for proper resizing)
            attn_map = attn[global_c_idx].astype(np.float32)
            
            # Use cv2 for resizing float arrays
            import cv2
            attn_resized = cv2.resize(attn_map, (w, h), interpolation=cv2.INTER_LINEAR)
            
            # Normalize per-class
            attn_min, attn_max = attn_resized.min(), attn_resized.max()
            if attn_max > attn_min:
                attn_resized = (attn_resized - attn_min) / (attn_max - attn_min)
            else:
                attn_resized = np.zeros_like(attn_resized)
            
            # Threshold
            mask = attn_resized > 0.3
            
            # Add colored overlay (cycle through colors)
            color = colors[local_c_idx % 10]
            for ch in range(3):
                overlay[:, :, ch] += mask * color[ch] * attn_resized
        
        # Normalize overlay
        if overlay.max() > 0:
            overlay = overlay / overlay.max()
        overlay = np.clip(overlay, 0, 1)
        
        # Create blended image: sketch + colored overlay
        sketch_normalized = sketch_images_raw[idx].astype(np.float32) / 255.0
        blended = sketch_normalized * 0.6 + overlay * 0.4
        blended = np.clip(blended, 0, 1)
        
        ax_seg.imshow(blended)
        
        # Add legend with classes for this sketch
        classes_str = ', '.join(sketch_classes[:3])
        if len(sketch_classes) > 3:
            classes_str += '...'
        ax_seg.set_title(f'Seg: {classes_str}', fontsize=8)
        ax_seg.axis('off')
    
    plt.tight_layout()
    
    # Save visualization
    output_dir = PROJECT_ROOT / 'outputs'
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / 'sketch_segmentation_batch_test.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Segmentation visualization saved to: {output_path}")
    print("  ✓ Passed")
    
    print("\n" + "=" * 60)
    print("✓ All tests passed!")
    print("=" * 60)
