"""
Generate Attention Masks for Freehand Sketches using Scene-Sketch-Segmentation

This script generates pseudo-ground-truth attention masks from freehand sketches
using the pre-trained semantic sketch encoder (Scene-Sketch-Segmentation).

These attention masks are used for training the SketchingReality model's 
attention supervision loss.

The process:
1. Load pre-trained Scene-Sketch-Segmentation model
2. Extract object classes from text captions using NLP
3. Compute CLIP-based similarity between sketch patches and class text embeddings
4. Generate binary attention masks at multiple resolutions (8x8, 16x16, 32x32, 64x64)

Usage:
    # Test on a few examples first:
    python src/data/generate_sketch_attention_masks.py \
        --mode test \
        --num_samples 5 \
        --visualize
    
    # Process full dataset:
    python src/data/generate_sketch_attention_masks.py \
        --mode full \
        --split train
"""

import os
import sys
import argparse
import pickle
import json
from pathlib import Path
from collections import OrderedDict
from typing import List, Dict, Tuple, Optional

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.colors import rgb_to_hsv, hsv_to_rgb
import cv2
from tqdm import tqdm

# Add Scene-Sketch-Segmentation to path
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'Scene-Sketch-Segmentation'))

import models
from torchvision.transforms import Compose, Resize, ToTensor, Normalize
from torchvision.transforms import InterpolationMode

# Try to import spacy for NLP-based object extraction
try:
    import spacy
    NLP_AVAILABLE = True
except ImportError:
    NLP_AVAILABLE = False
    print("Warning: spacy not available, using simple noun extraction")


# ============================================================================
# Common object vocabulary (from COCO and scene understanding)
# ============================================================================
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


class TokenMapper:
    """
    Map object classes to their token indices in the CLIP tokenizer.
    
    This is crucial for attention supervision - we need to know which
    cross-attention dimension corresponds to which object class.
    """
    
    def __init__(self):
        # Import CLIP tokenizer from Scene-Sketch-Segmentation
        from models.clip import _tokenizer, tokenize
        self.tokenizer = _tokenizer
        self.tokenize = tokenize
    
    def get_token_indices(self, caption: str, object_classes: List[str]) -> Dict[str, List[int]]:
        """
        Find token indices for each object class in the caption.
        
        Args:
            caption: Full text caption
            object_classes: List of object class names
        
        Returns:
            Dict[class_name, List[int]]: Token indices for each class
            
        Note:
            - Token index 0 is <|startoftext|>
            - Token index 76 is <|endoftext|> (for max_length=77)
            - Actual text tokens are in positions 1 to N
        """
        # Tokenize the caption
        tokens = self.tokenize([caption])[0]  # [77] tensor
        
        # Decode each token to get the text
        token_texts = []
        for i, tok_id in enumerate(tokens):
            tok_id = tok_id.item()
            if tok_id == 0:  # padding
                continue
            if tok_id == 49406:  # <|startoftext|>
                token_texts.append((i, '<|startoftext|>'))
            elif tok_id == 49407:  # <|endoftext|>
                token_texts.append((i, '<|endoftext|>'))
                break
            else:
                # Decode the token
                decoded = self.tokenizer.decode([tok_id])
                token_texts.append((i, decoded.strip()))
        
        result = {}
        caption_lower = caption.lower()
        
        for obj_class in object_classes:
            obj_lower = obj_class.lower()
            indices = []
            
            # Find all tokens that match or contain the object class
            for idx, tok_text in token_texts:
                tok_lower = tok_text.lower().strip()
                
                # Check for exact match or if token is part of the class name
                # CLIP tokenizer may split words into subwords
                if tok_lower == obj_lower:
                    indices.append(idx)
                elif obj_lower.startswith(tok_lower) and len(tok_lower) > 1:
                    # Subword match (e.g., "giraffe" -> "gir", "affe")
                    indices.append(idx)
                elif tok_lower.startswith(obj_lower):
                    # Token contains the class
                    indices.append(idx)
            
            # If no exact match found, try to find position in caption
            if not indices:
                # Find position of class word in caption
                pos = caption_lower.find(obj_lower)
                if pos >= 0:
                    # Count tokens up to this position
                    prefix = caption[:pos]
                    prefix_tokens = self.tokenize([prefix])[0]
                    # Find first non-special token after prefix
                    for i, tok_id in enumerate(prefix_tokens):
                        if tok_id.item() == 49407:  # endoftext
                            indices.append(max(1, i))  # Use position just before end
                            break
            
            # Fallback: if still no match, search through all tokens
            if not indices:
                for idx, tok_text in token_texts:
                    if idx == 0:  # Skip startoftext
                        continue
                    tok_lower = tok_text.lower().strip()
                    # Check if any part matches
                    if obj_lower in tok_lower or tok_lower in obj_lower:
                        indices.append(idx)
            
            result[obj_class] = indices if indices else [1]  # Default to first token if nothing found
        
        return result
    
    def get_tokenized_caption(self, caption: str) -> Tuple[torch.Tensor, List[str]]:
        """
        Get tokenized caption and decoded token strings.
        
        Returns:
            Tuple of (token_ids [77], list of decoded token strings)
        """
        tokens = self.tokenize([caption])[0]
        
        decoded = []
        for tok_id in tokens:
            tok_id = tok_id.item()
            if tok_id == 0:
                decoded.append('<pad>')
            elif tok_id == 49406:
                decoded.append('<start>')
            elif tok_id == 49407:
                decoded.append('<end>')
            else:
                decoded.append(self.tokenizer.decode([tok_id]).strip())
        
        return tokens, decoded


class ObjectExtractor:
    """Extract object classes from text captions using NLP."""
    
    def __init__(self):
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
    
    def extract_objects(self, text: str) -> List[str]:
        """Extract object nouns from text caption."""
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


class SketchAttentionMaskGenerator:
    """
    Generate attention masks from freehand sketches using Scene-Sketch-Segmentation.
    
    This uses the pre-trained CLIP-based sketch encoder to compute semantic 
    similarity between sketch patches and text class embeddings.
    """
    
    def __init__(
        self, 
        checkpoint_path: str,
        config_path: str = None,
        device: str = 'cuda',
        threshold: float = 0.5
    ):
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.threshold = threshold
        
        # Verify checkpoint exists and is not a Git LFS pointer
        self._verify_checkpoint(checkpoint_path)
        
        # Setup default config path
        if config_path is None:
            config_path = str(PROJECT_ROOT / 'Scene-Sketch-Segmentation/vpt/configs/prompt/cub.yaml')
        
        # Setup preprocessing (matching the original model)
        BICUBIC = InterpolationMode.BICUBIC
        self.preprocess = Compose([
            Resize((224, 224), interpolation=BICUBIC),
            ToTensor(),
            Normalize((0.48145466, 0.4578275, 0.40821073),
                     (0.26862954, 0.26130258, 0.27577711))
        ])
        
        # Load model using the same approach as demo.py
        from vpt.launch import default_argument_parser
        from utils import setup
        
        class Args:
            config_file = config_path
            opts = [
                'checkpoint_path', checkpoint_path,
                'threshold', str(threshold)
            ]
        
        args = Args()
        cfg = setup(args)
        
        # Load model
        print(f"Loading Scene-Sketch-Segmentation model from {checkpoint_path}...")
        self.model, _ = models.load("CS-ViT-B/16", device=self.device, cfg=cfg, train_bool=False)
        
        # Load checkpoint
        state_dict = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        
        # Remove 'module.' prefix if present (multi-GPU trained model)
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            name = k[7:] if k.startswith('module.') else k
            new_state_dict[name] = v
        
        self.model.load_state_dict(new_state_dict)
        self.model.eval()
        
        self.num_of_tokens = cfg.MODEL.PROMPT.NUM_TOKENS
        print(f"Model loaded successfully on {self.device}")
        print(f"Number of prompt tokens: {self.num_of_tokens}")
    
    def _verify_checkpoint(self, checkpoint_path: str):
        """Verify checkpoint is valid and not a Git LFS pointer."""
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        file_size = os.path.getsize(checkpoint_path)
        if file_size < 1000:  # Less than 1KB is likely a Git LFS pointer
            with open(checkpoint_path, 'r') as f:
                content = f.read()
                if 'git-lfs' in content:
                    raise ValueError(
                        f"Checkpoint at {checkpoint_path} is a Git LFS pointer, not the actual file.\n"
                        "Please download the actual checkpoint from:\n"
                        "https://drive.google.com/drive/folders/1TdA5B-cZWJOZgZzVzHhAAIEoM9NOBFvM\n"
                        "And save it as Scene-Sketch-Segmentation/sketch_seg_best_miou.pth"
                    )
    
    @torch.no_grad()
    def generate_masks(
        self,
        sketch: Image.Image,
        classes: List[str],
        target_sizes: List[int] = [8, 16, 32, 64],
        return_raw_similarity: bool = False
    ) -> Dict:
        """
        Generate per-class attention masks from a sketch.
        
        Args:
            sketch: PIL Image of the sketch (RGB)
            classes: List of object class names to segment
            target_sizes: Output mask resolutions for different attention layers
            return_raw_similarity: Whether to return raw similarity maps
        
        Returns:
            Dict with structure:
            {
                'masks': {size: {class_name: binary_mask}},
                'similarity': {class_name: raw_similarity_map} (if return_raw_similarity)
                'classes': List of classes
            }
        """
        if not classes:
            return {
                'masks': {size: {} for size in target_sizes},
                'classes': []
            }
        
        # Preprocess sketch
        sketch_tensor = self.preprocess(sketch).unsqueeze(0).to(self.device)
        
        # Encode text classes with prompt ensemble
        text_features = models.encode_text_with_prompt_ensemble(
            self.model, classes, self.device, no_module=True
        )
        redundant_features = models.encode_text_with_prompt_ensemble(
            self.model, [""], self.device, no_module=True
        )
        
        # Encode sketch - following the exact approach from demo.py and sketch_image_evaluation_multiseed.py
        sketch_features = self.model.encode_image(
            sketch_tensor,
            layers=[12],  # Use final layer
            text_features=text_features - redundant_features,
            mode="test"
        ).squeeze(0)  # Remove layer dimension, shape: [1, num_tokens+patches+1, 512]
        
        # Normalize features
        sketch_features = sketch_features / sketch_features.norm(dim=1, keepdim=True)
        
        # Compute similarity between patches and text
        # sketch_features: [1, num_patches+tokens+1, 512] (batch, sequence, feature)
        # text_features: [num_classes, 512]
        similarity = sketch_features @ (text_features - redundant_features).t()
        # similarity shape: [1, num_patches+tokens+1, num_classes]
        
        # Extract patch similarities (skip CLS, prompt tokens)
        # Index: [batch=0, tokens from num_of_tokens+1 onwards, all classes]
        patches_similarity = similarity[0, self.num_of_tokens + 1:, :]  # [196, num_classes]
        
        # Use the get_similarity_map function from utils.py for proper normalization
        # It expects shape [1, num_patches, num_classes]
        from utils import get_similarity_map
        pixel_similarity = get_similarity_map(patches_similarity.unsqueeze(0), sketch.size).cpu()
        # pixel_similarity shape: [H, W, num_classes]
        
        # Apply threshold
        pixel_similarity_thresholded = pixel_similarity.clone()
        pixel_similarity_thresholded[pixel_similarity_thresholded < self.threshold] = 0
        
        # Convert to array for mask generation [num_classes, H, W]
        pixel_similarity_array = pixel_similarity_thresholded.numpy().transpose(2, 0, 1)
        
        result = {
            'masks': {size: {} for size in target_sizes},
            'classes': classes
        }
        
        if return_raw_similarity:
            result['similarity'] = {}
        
        for i, class_name in enumerate(classes):
            # Get similarity map for this class
            class_sim = pixel_similarity_array[i]  # [H, W] normalized similarity
            
            if return_raw_similarity:
                # Store the raw (but normalized) similarity map
                result['similarity'][class_name] = pixel_similarity[:, :, i].numpy()
            
            # Generate masks at each target size
            for size in target_sizes:
                # Resize similarity map to target size
                resized = cv2.resize(class_sim, (size, size), interpolation=cv2.INTER_LINEAR)
                
                # Create binary mask (already thresholded, just need > 0)
                binary_mask = (resized > 0).astype(np.uint8)
                result['masks'][size][class_name] = binary_mask
        
        return result
    
    def generate_masks_from_path(
        self,
        sketch_path: str,
        classes: List[str],
        **kwargs
    ) -> Dict:
        """Load sketch from path and generate masks."""
        sketch = Image.open(sketch_path).convert('RGB')
        return self.generate_masks(sketch, classes, **kwargs)


def visualize_attention_masks(
    sketch_path: str,
    result: Dict,
    caption: str,
    output_path: str,
    show_similarity: bool = True
):
    """
    Visualize the generated attention masks.
    
    Creates a figure showing:
    - Original sketch with caption
    - Similarity heatmaps per class (if available)
    - Binary masks overlay on sketch
    - Combined segmentation
    """
    # Load sketch
    sketch = np.array(Image.open(sketch_path).convert('RGB'))
    classes = result['classes']
    
    if not classes:
        print(f"No classes found for {sketch_path}")
        return
    
    n_classes = len(classes)
    
    # Color map for classes
    colors = plt.cm.tab10(np.linspace(0, 1, max(n_classes, 10)))
    
    # Calculate figure layout
    # Row 1: Original sketch + similarity maps (1 + n_classes columns)
    # Row 2: Combined segmentation + individual masks (1 + n_classes columns)
    n_cols = max(n_classes + 1, 4)  # At least 4 columns
    n_rows = 2
    
    fig = plt.figure(figsize=(4 * n_cols, 4 * n_rows))
    
    # Row 1, Col 1: Original sketch with caption
    ax = fig.add_subplot(n_rows, n_cols, 1)
    ax.imshow(sketch)
    ax.set_title('Original Sketch', fontsize=10, fontweight='bold')
    ax.axis('off')
    
    # Add caption below
    caption_display = caption if len(caption) < 50 else caption[:47] + "..."
    ax.text(0.5, -0.1, f'"{caption_display}"', 
            transform=ax.transAxes, ha='center', fontsize=8,
            style='italic', wrap=True)
    
    # Row 1, Cols 2+: Similarity heatmaps per class
    if 'similarity' in result and show_similarity:
        for i, class_name in enumerate(classes):
            ax = fig.add_subplot(n_rows, n_cols, 2 + i)
            sim_map = result['similarity'].get(class_name, np.zeros_like(sketch[:,:,0]))
            
            # Create heatmap overlay
            ax.imshow(sketch, alpha=0.4)
            im = ax.imshow(sim_map, cmap='jet', alpha=0.7, vmin=0, vmax=1)
            ax.set_title(f'{class_name}', fontsize=9, fontweight='bold')
            ax.axis('off')
    
    # Row 2, Col 1: Combined segmentation
    ax = fig.add_subplot(n_rows, n_cols, n_cols + 1)
    
    # Create combined segmentation image
    combined = sketch.copy().astype(np.float32)
    all_masks = []
    
    for i, class_name in enumerate(classes):
        mask_64 = result['masks'][64].get(class_name, np.zeros((64, 64)))
        mask_full = cv2.resize(mask_64.astype(np.float32),
                               (sketch.shape[1], sketch.shape[0]),
                               interpolation=cv2.INTER_NEAREST)
        all_masks.append((mask_full, colors[i % len(colors)][:3], class_name))
    
    # Argmax to assign each pixel to best class
    if all_masks:
        stacked = np.stack([m[0] for m in all_masks], axis=0)
        best_class = np.argmax(stacked, axis=0)
        
        for i, (mask_full, color, class_name) in enumerate(all_masks):
            mask_region = (best_class == i) & (mask_full > 0)
            for c in range(3):
                combined[:, :, c] = np.where(
                    mask_region,
                    0.6 * color[c] * 255 + 0.4 * combined[:, :, c],
                    combined[:, :, c]
                )
    
    ax.imshow(combined.astype(np.uint8))
    ax.set_title('Combined Segmentation', fontsize=10, fontweight='bold')
    ax.axis('off')
    
    # Add legend
    legend_elements = [plt.Line2D([0], [0], marker='s', color='w', 
                                   markerfacecolor=colors[i % len(colors)],
                                   markersize=10, label=cls)
                       for i, cls in enumerate(classes)]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=7)
    
    # Row 2, Cols 2+: Individual class masks
    for i, class_name in enumerate(classes):
        ax = fig.add_subplot(n_rows, n_cols, n_cols + 2 + i)
        mask_64 = result['masks'][64].get(class_name, np.zeros((64, 64)))
        
        # Resize mask to sketch size for overlay
        mask_full = cv2.resize(mask_64.astype(np.float32), 
                               (sketch.shape[1], sketch.shape[0]),
                               interpolation=cv2.INTER_NEAREST)
        
        # Create colored overlay
        overlay = sketch.copy().astype(np.float32)
        color = colors[i % len(colors)][:3]
        for c in range(3):
            overlay[:, :, c] = np.where(
                mask_full > 0,
                0.5 * color[c] * 255 + 0.5 * overlay[:, :, c],
                overlay[:, :, c]
            )
        
        ax.imshow(overlay.astype(np.uint8))
        ax.set_title(f'{class_name} mask', fontsize=9)
        ax.axis('off')
    
    plt.tight_layout()
    
    # Create output directory if needed
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved visualization to {output_path}")


def process_single_sample(
    generator: SketchAttentionMaskGenerator,
    extractor: ObjectExtractor,
    token_mapper: 'TokenMapper',
    sketch_path: str,
    caption: str,
    output_path: str,
    visualize: bool = False,
    viz_output_path: str = None
) -> Dict:
    """
    Process a single sketch-caption pair.
    
    Returns:
        Dict with mask data and metadata
    """
    # Extract object classes from caption
    classes = extractor.extract_objects(caption)
    
    # Generate masks
    result = generator.generate_masks_from_path(
        sketch_path,
        classes,
        return_raw_similarity=visualize
    )
    
    # Get token indices for each class
    token_indices = token_mapper.get_token_indices(caption, classes)
    
    # Add metadata
    result['caption'] = caption
    result['sketch_path'] = str(sketch_path)
    result['token_indices'] = token_indices
    
    # Save masks
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    with open(output_path, 'wb') as f:
        # Save masks, classes, and token indices
        save_data = {
            'caption': caption,
            'classes': result['classes'],
            'masks': result['masks'],
            'token_indices': token_indices  # {class_name: [token_idx1, token_idx2, ...]}
        }
        pickle.dump(save_data, f)
    
    # Visualize if requested
    if visualize and viz_output_path:
        visualize_attention_masks(sketch_path, result, caption, viz_output_path)
    
    return result


def collect_dataset_samples(
    data_dir: Path,
    split: str = 'train'
) -> List[Tuple[str, str, str]]:
    """
    Collect all sketch-caption pairs from the dataset.
    
    Returns:
        List of (sketch_path, caption_path, sample_id) tuples
    """
    samples = []
    
    if split == 'train':
        sketch_dir = data_dir / 'train' / 'sketches'
        caption_dir = data_dir / 'train' / 'text'
        
        # Train set has sharded folders (6, 7, 8, ..., 100)
        for shard_folder in sorted(sketch_dir.iterdir()):
            if not shard_folder.is_dir():
                continue
            
            for sketch_file in sorted(shard_folder.glob('*.jpg')):
                sample_id = sketch_file.stem  # e.g., 000000041713
                caption_file = caption_dir / shard_folder.name / f'{sample_id}.txt'
                
                if caption_file.exists():
                    samples.append((str(sketch_file), str(caption_file), 
                                  f'{shard_folder.name}/{sample_id}'))
    
    elif split in ['val', 'test']:
        sketch_dir = data_dir / split / 'sketches'
        caption_dir = data_dir / split / 'captions'
        
        # Val/Test have flat structure
        for sketch_file in sorted(sketch_dir.glob('*.png')):
            sample_id = sketch_file.stem
            caption_file = caption_dir / f'{sample_id}.txt'
            
            if caption_file.exists():
                samples.append((str(sketch_file), str(caption_file), sample_id))
    
    return samples


def main():
    parser = argparse.ArgumentParser(
        description='Generate attention masks for freehand sketches'
    )
    parser.add_argument('--mode', type=str, choices=['test', 'full'], default='test',
                       help='test: process few samples for validation, full: process all')
    parser.add_argument('--num_samples', type=int, default=5,
                       help='Number of samples to process in test mode')
    parser.add_argument('--split', type=str, default='train',
                       choices=['train', 'val', 'test'],
                       help='Dataset split to process')
    parser.add_argument('--visualize', action='store_true',
                       help='Generate visualization images')
    parser.add_argument('--data_dir', type=str, 
                       default=str(PROJECT_ROOT / 'fscoco-seg'),
                       help='Path to fscoco-seg dataset')
    parser.add_argument('--output_dir', type=str,
                       default=str(PROJECT_ROOT / 'data' / 'attention_masks' / 'freehand'),
                       help='Output directory for masks')
    parser.add_argument('--viz_dir', type=str,
                       default=str(PROJECT_ROOT / 'data' / 'attention_masks_viz'),
                       help='Output directory for visualizations')
    parser.add_argument('--checkpoint', type=str,
                       default=str(PROJECT_ROOT / 'Scene-Sketch-Segmentation' / 'sketch_seg_best_miou.pth'),
                       help='Path to sketch segmentation checkpoint')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Similarity threshold for binary masks')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda/cpu)')
    
    args = parser.parse_args()
    
    # Setup paths
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    viz_dir = Path(args.viz_dir)
    
    # Collect samples
    print(f"Collecting samples from {data_dir}...")
    samples = collect_dataset_samples(data_dir, args.split)
    print(f"Found {len(samples)} samples in {args.split} split")
    
    if not samples:
        print("No samples found! Check the data directory.")
        return
    
    # Limit samples for test mode
    if args.mode == 'test':
        samples = samples[:args.num_samples]
        print(f"Test mode: processing {len(samples)} samples")
    
    # Initialize generator, extractor, and token mapper
    print("Initializing models...")
    generator = SketchAttentionMaskGenerator(
        checkpoint_path=args.checkpoint,
        device=args.device,
        threshold=args.threshold
    )
    extractor = ObjectExtractor()
    token_mapper = TokenMapper()
    
    # Process samples
    print("Processing samples...")
    results_summary = []
    
    for sketch_path, caption_path, sample_id in tqdm(samples, desc="Generating masks"):
        try:
            # Load caption
            with open(caption_path, 'r') as f:
                caption = f.read().strip()
            
            # Output paths
            mask_output = output_dir / args.split / f'{sample_id}.pkl'
            viz_output = viz_dir / args.split / f'{sample_id}.png' if args.visualize else None
            
            # Process
            result = process_single_sample(
                generator=generator,
                extractor=extractor,
                token_mapper=token_mapper,
                sketch_path=sketch_path,
                caption=caption,
                output_path=str(mask_output),
                visualize=args.visualize,
                viz_output_path=str(viz_output) if viz_output else None
            )
            
            results_summary.append({
                'sample_id': sample_id,
                'caption': caption,
                'classes': result['classes'],
                'token_indices': result.get('token_indices', {}),
                'num_classes': len(result['classes'])
            })
            
        except Exception as e:
            print(f"Error processing {sample_id}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Print summary
    print("\n" + "=" * 60)
    print("PROCESSING SUMMARY")
    print("=" * 60)
    print(f"Processed: {len(results_summary)} / {len(samples)} samples")
    
    if results_summary:
        avg_classes = np.mean([r['num_classes'] for r in results_summary])
        print(f"Average classes per sample: {avg_classes:.2f}")
        
        # Show some examples
        print("\nSample results:")
        for r in results_summary[:5]:
            print(f"  {r['sample_id']}: {r['caption']}")
            print(f"    -> Classes: {r['classes']}")
            print(f"    -> Token indices: {r['token_indices']}")
    
    print(f"\nMasks saved to: {output_dir}")
    if args.visualize:
        print(f"Visualizations saved to: {viz_dir}")
    
    print("\n" + "=" * 60)
    if args.mode == 'test':
        print("Test mode complete. Check the visualizations to verify quality.")
        print("To process the full dataset, run with --mode full")


if __name__ == '__main__':
    main()
