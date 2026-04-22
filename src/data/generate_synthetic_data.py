"""
Generate Synthetic Sketches and Segmentation Masks for SketchingReality Training

This script creates synthetic training data by:
1. Center-cropping original COCO images to 512x512
2. Generating synthetic sketches using PiDiNet edge detection (with Canny fallback)
3. Segmenting objects in images using SAM (Segment Anything Model)
4. Creating attention masks at multiple resolutions (8x8, 16x16, 32x32, 64x64)

The synthetic data uses the SAME object classes extracted from the freehand sketch captions,
ensuring consistency between freehand and synthetic training samples.

Usage:
    # Test on a few examples first:
    python src/data/generate_synthetic_data.py \
        --mode test \
        --num_samples 5 \
        --visualize
    
    # Process full dataset:
    python src/data/generate_synthetic_data.py \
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
from typing import List, Dict, Tuple, Optional, Union

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import cv2
from tqdm import tqdm

# Add project paths
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / 'Scene-Sketch-Segmentation'))

# Import from our freehand script for consistency
from generate_sketch_attention_masks import (
    ObjectExtractor, TokenMapper, COMMON_NOUNS, PLURAL_MAPPINGS
)


# ============================================================================
# Image Processing Utilities
# ============================================================================

def center_crop_to_square(image: np.ndarray, target_size: int = 512) -> np.ndarray:
    """
    Center crop an image to a square and resize to target size.
    
    Args:
        image: Input image [H, W, C] or [H, W]
        target_size: Output size (square)
    
    Returns:
        Cropped and resized image [target_size, target_size, C]
    """
    h, w = image.shape[:2]
    
    # Determine crop size (minimum of height and width)
    crop_size = min(h, w)
    
    # Calculate crop coordinates (center crop)
    start_y = (h - crop_size) // 2
    start_x = (w - crop_size) // 2
    
    # Crop
    if len(image.shape) == 3:
        cropped = image[start_y:start_y + crop_size, start_x:start_x + crop_size, :]
    else:
        cropped = image[start_y:start_y + crop_size, start_x:start_x + crop_size]
    
    # Resize to target size
    resized = cv2.resize(cropped, (target_size, target_size), interpolation=cv2.INTER_LANCZOS4)
    
    return resized


def get_crop_transform(orig_h: int, orig_w: int, target_size: int = 512) -> Dict:
    """
    Get the transformation parameters for center crop.
    Used to transform segmentation masks consistently.
    
    Returns:
        Dict with crop and resize parameters
    """
    crop_size = min(orig_h, orig_w)
    start_y = (orig_h - crop_size) // 2
    start_x = (orig_w - crop_size) // 2
    scale = target_size / crop_size
    
    return {
        'crop_y': start_y,
        'crop_x': start_x,
        'crop_size': crop_size,
        'target_size': target_size,
        'scale': scale
    }


def transform_mask_to_cropped(mask: np.ndarray, transform: Dict) -> np.ndarray:
    """
    Apply the same center crop transform to a segmentation mask.
    """
    h, w = mask.shape[:2]
    
    # Crop
    cropped = mask[
        transform['crop_y']:transform['crop_y'] + transform['crop_size'],
        transform['crop_x']:transform['crop_x'] + transform['crop_size']
    ]
    
    # Resize (use INTER_NEAREST for binary masks)
    resized = cv2.resize(
        cropped.astype(np.float32), 
        (transform['target_size'], transform['target_size']),
        interpolation=cv2.INTER_NEAREST
    )
    
    return (resized > 0.5).astype(np.uint8)


# ============================================================================
# Synthetic Sketch Generation using PiDiNet
# ============================================================================

class PiDiNetSketchGenerator:
    """
    Generate synthetic sketches using PiDiNet edge detection.
    PiDiNet (Pixel Difference Network) produces cleaner, more sketch-like edges
    compared to Canny edge detection.
    """
    
    def __init__(self, model_path: str = None, device: str = 'cuda'):
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.use_pidinet = False
        self.model = None
        
        # Try to load PiDiNet
        try:
            self._load_pidinet(model_path)
            self.use_pidinet = True
            print(f"PiDiNet loaded successfully on {self.device}")
        except Exception as e:
            print(f"PiDiNet loading failed ({e}), falling back to Canny edge detection")
            self.use_pidinet = False
    
    def _load_pidinet(self, model_path: str = None):
        """Load PiDiNet model from the cloned repository."""
        import importlib.util
        import types
        
        # Path to pidinet modules
        pidinet_path = PROJECT_ROOT / 'pidinet'
        if not pidinet_path.exists():
            raise FileNotFoundError(f"PiDiNet directory not found at {pidinet_path}")
        
        # Create a fake package for pidinet models
        pidinet_models = types.ModuleType('pidinet_models')
        sys.modules['pidinet_models'] = pidinet_models
        
        # Load ops module
        ops_spec = importlib.util.spec_from_file_location(
            "pidinet_models.ops",
            str(pidinet_path / 'models' / 'ops.py')
        )
        ops_module = importlib.util.module_from_spec(ops_spec)
        sys.modules['pidinet_models.ops'] = ops_module
        ops_spec.loader.exec_module(ops_module)
        
        # Load config module
        config_spec = importlib.util.spec_from_file_location(
            "pidinet_models.config", 
            str(pidinet_path / 'models' / 'config.py')
        )
        config_module = importlib.util.module_from_spec(config_spec)
        sys.modules['pidinet_models.config'] = config_module
        config_spec.loader.exec_module(config_module)
        
        # Create a modified version of pidinet.py with corrected imports
        with open(pidinet_path / 'models' / 'pidinet.py', 'r') as f:
            pidinet_code = f.read()
        
        # Replace relative imports with our fake package imports
        pidinet_code = pidinet_code.replace('from .ops import Conv2d', 'from pidinet_models.ops import Conv2d')
        pidinet_code = pidinet_code.replace('from .config import config_model, config_model_converted', 
                                           'from pidinet_models.config import config_model, config_model_converted')
        
        # Execute the modified code
        pidinet_namespace = {'__name__': 'pidinet_models.pidinet'}
        exec(compile(pidinet_code, str(pidinet_path / 'models' / 'pidinet.py'), 'exec'), pidinet_namespace)
        
        PiDiNet = pidinet_namespace['PiDiNet']
        
        # Find model checkpoint
        if model_path is None:
            possible_paths = [
                pidinet_path / 'trained_models' / 'table5_pidinet.pth',
                pidinet_path / 'trained_models' / 'table7_pidinet.pth',
                PROJECT_ROOT / 'checkpoints' / 'pidinet.pth',
            ]
            for path in possible_paths:
                if path.exists():
                    model_path = str(path)
                    break
        
        if model_path is None or not os.path.exists(model_path):
            raise FileNotFoundError(
                "PiDiNet checkpoint not found. Expected at pidinet/trained_models/table5_pidinet.pth"
            )
        
        # Create model with correct config (table5 uses 'carv4' config)
        pdcs = config_module.config_model('carv4')
        self.model = PiDiNet(60, pdcs, dil=24, sa=True)
        
        # Load weights
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
        
        # Handle DataParallel state dict
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('module.'):
                new_state_dict[k[7:]] = v
            else:
                new_state_dict[k] = v
        
        self.model.load_state_dict(new_state_dict)
        self.model.to(self.device)
        self.model.eval()
        
        print(f"Loaded PiDiNet from {model_path}")
    
    @torch.no_grad()
    def generate(self, image: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        Generate sketch-like edge map from image using PiDiNet.
        
        Args:
            image: RGB image [H, W, 3] uint8
            threshold: Edge threshold (0-1), lower = more edges
        
        Returns:
            sketch: Binary sketch [H, W] uint8 (0=stroke, 255=background)
        """
        if not self.use_pidinet or self.model is None:
            return self._generate_canny(image, threshold)
        
        h, w = image.shape[:2]
        
        # Preprocess: normalize to [0, 1] and convert to tensor
        img_tensor = torch.from_numpy(image).float() / 255.0
        img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]
        img_tensor = img_tensor.to(self.device)
        
        # Run PiDiNet
        outputs = self.model(img_tensor)
        
        # PiDiNet returns multiple outputs, use the fused output (last one)
        # The outputs are already in [0, 1] range (sigmoid applied internally)
        if isinstance(outputs, (list, tuple)):
            edge_map = outputs[-1]
        else:
            edge_map = outputs
        
        # Convert to numpy (no need for sigmoid - already applied in model)
        edge_map = edge_map.squeeze().cpu().numpy()
        
        # Resize if needed
        if edge_map.shape != (h, w):
            edge_map = cv2.resize(edge_map, (w, h), interpolation=cv2.INTER_LINEAR)
        
        # Convert to binary sketch (white background, black strokes)
        # PiDiNet outputs edge probability, so high values = edges
        # Use a lower threshold since edges should be sparse
        sketch = np.where(edge_map > threshold, 0, 255).astype(np.uint8)
        
        return sketch
    
    def _generate_canny(self, image: np.ndarray, threshold: float = 0.3) -> np.ndarray:
        """
        Fallback: Generate sketch using Canny edge detection.
        """
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Adaptive thresholds based on image statistics
        median_val = np.median(blurred)
        low_threshold = int(max(0, (1.0 - threshold) * median_val * 0.5))
        high_threshold = int(min(255, (1.0 + threshold) * median_val))
        
        # Canny edge detection
        edges = cv2.Canny(blurred, low_threshold, high_threshold)
        
        # Dilate slightly to make lines thicker (more sketch-like)
        kernel = np.ones((2, 2), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=1)
        
        # Invert (white background, black strokes)
        sketch = 255 - edges
        
        return sketch


# ============================================================================
# GroundingDINO + SAM Segmentation
# ============================================================================

class GroundedSAMSegmenter:
    """
    Segment objects in images using GroundingDINO for detection + SAM for segmentation.
    This provides much tighter, more accurate segmentation than automatic mask generation.
    """
    
    def __init__(
        self, 
        sam_checkpoint: str = None,
        grounding_dino_checkpoint: str = None,
        grounding_dino_config: str = None,
        model_type: str = 'vit_h',
        device: str = 'cuda'
    ):
        self.device = device if torch.cuda.is_available() else 'cpu'
        
        # Find SAM checkpoint
        if sam_checkpoint is None:
            possible_paths = [
                Path.home() / 'multiview/flux_kontext/sam_vit_h_4b8939.pth',
                Path.home() / '.cache/torch/hub/checkpoints/sam_vit_h_4b8939.pth',
                Path.home() / 'sam_checkpoints/sam_vit_h_4b8939.pth',
                PROJECT_ROOT / 'checkpoints/sam_vit_h_4b8939.pth',
            ]
            for path in possible_paths:
                if path.exists():
                    sam_checkpoint = str(path)
                    break
        
        if sam_checkpoint is None or not os.path.exists(sam_checkpoint):
            raise FileNotFoundError(
                "SAM checkpoint not found. Please download from:\n"
                "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
            )
        
        # Find GroundingDINO checkpoint
        if grounding_dino_checkpoint is None:
            possible_paths = [
                Path.home() / 'multiview/flux_kontext/groundingdino_swint_ogc.pth',
                Path.home() / '.cache/torch/hub/checkpoints/groundingdino_swint_ogc.pth',
                PROJECT_ROOT / 'checkpoints/groundingdino_swint_ogc.pth',
            ]
            for path in possible_paths:
                if path.exists():
                    grounding_dino_checkpoint = str(path)
                    break
        
        if grounding_dino_checkpoint is None or not os.path.exists(grounding_dino_checkpoint):
            raise FileNotFoundError(
                "GroundingDINO checkpoint not found. Please download from:\n"
                "https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth"
            )
        
        print(f"Loading SAM model from {sam_checkpoint}...")
        
        from segment_anything import sam_model_registry, SamPredictor
        
        self.sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
        self.sam.to(device=self.device)
        self.sam.eval()
        self.sam_predictor = SamPredictor(self.sam)
        
        print(f"SAM loaded successfully on {self.device}")
        
        # Load GroundingDINO
        print(f"Loading GroundingDINO from {grounding_dino_checkpoint}...")
        self._load_grounding_dino(grounding_dino_checkpoint, grounding_dino_config)
        print(f"GroundingDINO loaded successfully")
    
    def _load_grounding_dino(self, checkpoint_path: str, config_path: str = None):
        """Load GroundingDINO model."""
        from groundingdino.util.inference import load_model
        
        # Find config file
        if config_path is None:
            # Try to find the config in the groundingdino package
            try:
                import groundingdino
                pkg_path = Path(groundingdino.__file__).parent
                config_path = str(pkg_path / 'config' / 'GroundingDINO_SwinT_OGC.py')
                if not os.path.exists(config_path):
                    # Try alternative path
                    config_path = str(pkg_path / 'config' / 'GroundingDINO_SwinT_OGC.cfg.py')
            except:
                pass
        
        # If still not found, create a minimal config
        if config_path is None or not os.path.exists(config_path):
            # Use the groundingdino package's default config loading
            self.grounding_dino = load_model(
                "groundingdino/config/GroundingDINO_SwinT_OGC.py",
                checkpoint_path,
                device=self.device
            )
        else:
            self.grounding_dino = load_model(config_path, checkpoint_path, device=self.device)
        
        self.grounding_dino.eval()
    
    def segment_with_classes(
        self,
        image: np.ndarray,
        classes: List[str],
        box_threshold: float = 0.25,
        text_threshold: float = 0.2
    ) -> Dict[str, np.ndarray]:
        """
        Segment objects using GroundingDINO + SAM.
        
        Args:
            image: RGB image [H, W, 3]
            classes: List of object class names to find
            box_threshold: Detection confidence threshold for boxes
            text_threshold: Text matching threshold
        
        Returns:
            Dict[class_name, binary_mask]: Segmentation mask for each class
        """
        if not classes:
            return {}
        
        from groundingdino.util.inference import predict
        import groundingdino.datasets.transforms as T
        
        # Prepare image for GroundingDINO
        transform = T.Compose([
            T.RandomResize([800], max_size=1333),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        
        pil_image = Image.fromarray(image)
        image_transformed, _ = transform(pil_image, None)
        
        # Create text prompt (join classes with " . ")
        text_prompt = " . ".join(classes) + " ."
        
        # Run GroundingDINO detection
        boxes, logits, phrases = predict(
            model=self.grounding_dino,
            image=image_transformed,
            caption=text_prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            device=self.device
        )
        
        if len(boxes) == 0:
            return {}
        
        # Convert boxes from normalized to pixel coordinates
        h, w = image.shape[:2]
        boxes_pixel = boxes.clone()
        boxes_pixel[:, 0] *= w  # x_center
        boxes_pixel[:, 1] *= h  # y_center
        boxes_pixel[:, 2] *= w  # width
        boxes_pixel[:, 3] *= h  # height
        
        # Convert from center format to corner format for SAM
        boxes_xyxy = torch.zeros_like(boxes_pixel)
        boxes_xyxy[:, 0] = boxes_pixel[:, 0] - boxes_pixel[:, 2] / 2  # x1
        boxes_xyxy[:, 1] = boxes_pixel[:, 1] - boxes_pixel[:, 3] / 2  # y1
        boxes_xyxy[:, 2] = boxes_pixel[:, 0] + boxes_pixel[:, 2] / 2  # x2
        boxes_xyxy[:, 3] = boxes_pixel[:, 1] + boxes_pixel[:, 3] / 2  # y2
        
        # Set SAM image
        self.sam_predictor.set_image(image)
        
        # Segment each detection with SAM
        result = {c: np.zeros(image.shape[:2], dtype=np.uint8) for c in classes}
        
        for i, (box, logit, phrase) in enumerate(zip(boxes_xyxy, logits, phrases)):
            # Match phrase to class
            phrase_lower = phrase.lower().strip()
            matched_class = None
            
            for c in classes:
                c_lower = c.lower()
                if phrase_lower == c_lower or phrase_lower in c_lower or c_lower in phrase_lower:
                    matched_class = c
                    break
            
            if matched_class is None:
                continue
            
            # Get SAM segmentation for this box
            box_np = box.cpu().numpy()
            
            masks, scores, _ = self.sam_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=box_np,
                multimask_output=True
            )
            
            # Use the mask with highest score
            best_mask_idx = np.argmax(scores)
            mask = masks[best_mask_idx].astype(np.uint8)
            
            # Merge with existing mask for this class (union)
            result[matched_class] = np.maximum(result[matched_class], mask)
        
        # Remove empty masks
        result = {k: v for k, v in result.items() if v.sum() > 0}
        
        return result


# Keep SAMSegmenter as fallback
class SAMSegmenter:
    """
    Segment objects in images using SAM (Segment Anything Model).
    Uses text prompts via GroundingDINO or falls back to automatic mask generation.
    """
    
    def __init__(
        self, 
        sam_checkpoint: str = None,
        model_type: str = 'vit_h',
        device: str = 'cuda'
    ):
        self.device = device if torch.cuda.is_available() else 'cpu'
        
        # Find SAM checkpoint
        if sam_checkpoint is None:
            # Try common locations
            possible_paths = [
                Path.home() / 'multiview/flux_kontext/sam_vit_h_4b8939.pth',
                Path.home() / '.cache/torch/hub/checkpoints/sam_vit_h_4b8939.pth',
                Path.home() / 'sam_checkpoints/sam_vit_h_4b8939.pth',
                PROJECT_ROOT / 'checkpoints/sam_vit_h_4b8939.pth',
            ]
            for path in possible_paths:
                if path.exists():
                    sam_checkpoint = str(path)
                    break
        
        if sam_checkpoint is None or not os.path.exists(sam_checkpoint):
            raise FileNotFoundError(
                "SAM checkpoint not found. Please download from:\n"
                "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
            )
        
        print(f"Loading SAM model from {sam_checkpoint}...")
        
        from segment_anything import sam_model_registry, SamPredictor, SamAutomaticMaskGenerator
        
        self.sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
        self.sam.to(device=self.device)
        self.sam.eval()
        
        self.predictor = SamPredictor(self.sam)
        self.auto_generator = SamAutomaticMaskGenerator(
            self.sam,
            points_per_side=32,
            pred_iou_thresh=0.86,
            stability_score_thresh=0.92,
            crop_n_layers=1,
            crop_n_points_downscale_factor=2,
            min_mask_region_area=100,
        )
        
        print(f"SAM loaded successfully on {self.device}")
        
        # Try to load GroundingDINO for text-based segmentation
        self.grounding_dino = None
        self._try_load_grounding_dino()
    
    def _try_load_grounding_dino(self):
        """Try to load GroundingDINO for text-guided segmentation."""
        try:
            from groundingdino.util.inference import load_model, load_image, predict
            # This would require GroundingDINO installation
            print("GroundingDINO available for text-guided segmentation")
            self.grounding_dino = True
        except ImportError:
            print("GroundingDINO not available, using automatic mask generation with CLIP matching")
            self.grounding_dino = None
    
    def segment_with_classes(
        self,
        image: np.ndarray,
        classes: List[str],
        threshold: float = 0.2  # Lower threshold for better recall
    ) -> Dict[str, np.ndarray]:
        """
        Segment an image and match masks to object classes.
        
        Args:
            image: RGB image [H, W, 3]
            classes: List of object class names to find
            threshold: CLIP similarity threshold for class matching
        
        Returns:
            Dict[class_name, binary_mask]: Segmentation mask for each class
        """
        if not classes:
            return {}
        
        # Generate all masks using automatic mask generator
        self.predictor.set_image(image)
        masks_data = self.auto_generator.generate(image)
        
        if not masks_data:
            return {}
        
        # Use CLIP to match masks to classes
        return self._match_masks_to_classes_clip(image, masks_data, classes, threshold)
    
    def _match_masks_to_classes_clip(
        self,
        image: np.ndarray,
        masks_data: List[Dict],
        classes: List[str],
        threshold: float = 0.2  # Lower threshold for better recall
    ) -> Dict[str, np.ndarray]:
        """
        Match SAM masks to object classes using CLIP similarity.
        """
        try:
            # Try open_clip first (more commonly available)
            import open_clip
            
            # Load CLIP model (cached after first load)
            if not hasattr(self, 'clip_model'):
                self.clip_model, _, self.clip_preprocess = open_clip.create_model_and_transforms(
                    'ViT-B-32', pretrained='openai'
                )
                self.clip_model = self.clip_model.to(self.device)
                self.clip_model.eval()
                self.tokenizer = open_clip.get_tokenizer('ViT-B-32')
            
            # Create multiple prompts for each class for better matching
            prompts_per_class = []
            class_indices = []
            for i, c in enumerate(classes):
                # Multiple prompts for each class
                prompts = [
                    f"a photo of a {c}",
                    f"a {c}",
                    f"{c}",
                    f"a photo containing a {c}",
                ]
                prompts_per_class.extend(prompts)
                class_indices.extend([i] * len(prompts))
            
            text_tokens = self.tokenizer(prompts_per_class).to(self.device)
            with torch.no_grad():
                all_text_features = self.clip_model.encode_text(text_tokens)
                all_text_features = all_text_features / all_text_features.norm(dim=-1, keepdim=True)
            
            result = {c: np.zeros(image.shape[:2], dtype=np.uint8) for c in classes}
            best_scores = {c: 0.0 for c in classes}  # Track best score per class
            
            # Sort masks by area (larger first) to prioritize main objects
            masks_data = sorted(masks_data, key=lambda x: x['area'], reverse=True)
            
            # For each mask, compute CLIP embedding of the masked region
            for mask_info in masks_data:
                mask = mask_info['segmentation']
                
                # Extract masked region
                bbox = mask_info['bbox']  # [x, y, w, h]
                x, y, w, h = [int(v) for v in bbox]
                
                # Skip very small regions (but allow medium-sized ones)
                if w < 5 or h < 5:
                    continue
                
                # Crop the region
                region = image[y:y+h, x:x+w].copy()
                if region.size == 0:
                    continue
                
                # Apply mask to region
                region_mask = mask[y:y+h, x:x+w]
                
                # Create masked image (set background to gray)
                masked_region = region.copy()
                masked_region[~region_mask] = 128
                
                # Preprocess for CLIP
                pil_image = Image.fromarray(masked_region)
                image_input = self.clip_preprocess(pil_image).unsqueeze(0).to(self.device)
                
                # Get image embedding
                with torch.no_grad():
                    image_features = self.clip_model.encode_image(image_input)
                    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                
                # Compute similarity with all prompts
                similarities = (image_features @ all_text_features.T).squeeze(0)
                
                # Get max similarity per class (across all prompts for that class)
                class_similarities = []
                for i in range(len(classes)):
                    # Get all prompt indices for this class
                    prompt_indices = [j for j, ci in enumerate(class_indices) if ci == i]
                    max_sim = similarities[prompt_indices].max().item()
                    class_similarities.append(max_sim)
                
                # Find best matching class
                best_idx = np.argmax(class_similarities)
                best_sim = class_similarities[best_idx]
                
                if best_sim > threshold:
                    best_class = classes[best_idx]
                    # Merge with existing mask (union)
                    result[best_class] = np.maximum(result[best_class], mask.astype(np.uint8))
                    best_scores[best_class] = max(best_scores[best_class], best_sim)
            
            # Remove empty masks
            result = {k: v for k, v in result.items() if v.sum() > 0}
            
            return result
            
        except ImportError:
            print("CLIP/open_clip not available, using area-based heuristic")
            return self._match_masks_heuristic(masks_data, classes)
    
    def _match_masks_heuristic(
        self,
        masks_data: List[Dict],
        classes: List[str]
    ) -> Dict[str, np.ndarray]:
        """
        Fallback: Match masks to classes based on size heuristics.
        Assigns largest masks to classes in order.
        """
        # Sort masks by area (largest first)
        sorted_masks = sorted(masks_data, key=lambda x: x['area'], reverse=True)
        
        result = {}
        used_masks = set()
        
        for class_name in classes:
            # Find the largest unused mask
            for i, mask_info in enumerate(sorted_masks):
                if i not in used_masks:
                    result[class_name] = mask_info['segmentation'].astype(np.uint8)
                    used_masks.add(i)
                    break
        
        return result


# ============================================================================
# Main Processing Pipeline
# ============================================================================

def process_single_sample(
    image_path: str,
    caption: str,
    classes: List[str],
    token_indices: Dict[str, List[int]],
    sketch_generator: PiDiNetSketchGenerator,
    segmenter: SAMSegmenter,
    output_dir: Path,
    sample_id: str,
    target_size: int = 512,
    target_resolutions: List[int] = [8, 16, 32, 64],
    visualize: bool = False,
    viz_output_path: str = None
) -> Dict:
    """
    Process a single image to generate synthetic sketch and segmentation masks.
    
    Returns:
        Dict with all data needed for training
    """
    # Load image
    image = np.array(Image.open(image_path).convert('RGB'))
    orig_h, orig_w = image.shape[:2]
    
    # Get crop transform
    transform = get_crop_transform(orig_h, orig_w, target_size)
    
    # Center crop image
    cropped_image = center_crop_to_square(image, target_size)
    
    # Generate synthetic sketch
    synthetic_sketch = sketch_generator.generate(cropped_image)
    
    # Segment the cropped image using SAM
    segmentation_masks = segmenter.segment_with_classes(cropped_image, classes)
    
    # Create multi-resolution attention masks
    attention_masks = {res: {} for res in target_resolutions}
    
    for class_name, full_mask in segmentation_masks.items():
        for res in target_resolutions:
            # Resize mask to target resolution
            resized_mask = cv2.resize(
                full_mask.astype(np.float32),
                (res, res),
                interpolation=cv2.INTER_AREA
            )
            # Binarize
            attention_masks[res][class_name] = (resized_mask > 0.5).astype(np.uint8)
    
    # Prepare output data
    result = {
        'caption': caption,
        'classes': classes,
        'token_indices': token_indices,
        'masks': attention_masks,
        'is_synthetic': True
    }
    
    # Handle sharded sample_id (e.g., "10/000000041713")
    if '/' in str(sample_id):
        shard_folder, base_id = sample_id.rsplit('/', 1)
    else:
        shard_folder = None
        base_id = sample_id
    
    # Save cropped image
    image_output_dir = output_dir / 'images'
    if shard_folder:
        image_output_dir = image_output_dir / shard_folder
    image_output_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(cropped_image).save(image_output_dir / f'{base_id}.jpg', quality=95)
    
    # Save synthetic sketch
    sketch_output_dir = output_dir / 'sketches'
    if shard_folder:
        sketch_output_dir = sketch_output_dir / shard_folder
    sketch_output_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(synthetic_sketch).save(sketch_output_dir / f'{base_id}.png')
    
    # Save attention masks
    mask_output_dir = output_dir / 'attention_masks'
    if shard_folder:
        mask_output_dir = mask_output_dir / shard_folder
    mask_output_dir.mkdir(parents=True, exist_ok=True)
    with open(mask_output_dir / f'{base_id}.pkl', 'wb') as f:
        pickle.dump(result, f)
    
    # Visualize if requested
    if visualize and viz_output_path:
        visualize_synthetic_data(
            cropped_image, synthetic_sketch, segmentation_masks,
            caption, classes, viz_output_path
        )
    
    return result


def visualize_synthetic_data(
    image: np.ndarray,
    sketch: np.ndarray,
    masks: Dict[str, np.ndarray],
    caption: str,
    classes: List[str],
    output_path: str
):
    """Create visualization of synthetic data."""
    n_classes = max(len(classes), 1)
    n_cols = 3 + n_classes
    
    fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 4))
    
    # Original image
    axes[0].imshow(image)
    axes[0].set_title('Cropped Image', fontsize=10, fontweight='bold')
    axes[0].axis('off')
    
    # Synthetic sketch
    axes[1].imshow(sketch, cmap='gray')
    axes[1].set_title('Synthetic Sketch', fontsize=10, fontweight='bold')
    axes[1].axis('off')
    
    # Combined segmentation
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(masks), 10)))
    combined = image.copy().astype(np.float32)
    
    for i, (class_name, mask) in enumerate(masks.items()):
        color = colors[i % len(colors)][:3]
        for c in range(3):
            combined[:, :, c] = np.where(
                mask > 0,
                0.5 * color[c] * 255 + 0.5 * combined[:, :, c],
                combined[:, :, c]
            )
    
    axes[2].imshow(combined.astype(np.uint8))
    axes[2].set_title('SAM Segmentation', fontsize=10, fontweight='bold')
    axes[2].axis('off')
    
    # Individual class masks
    for i, (class_name, mask) in enumerate(masks.items()):
        if i + 3 < len(axes):
            overlay = image.copy().astype(np.float32)
            color = colors[i % len(colors)][:3]
            for c in range(3):
                overlay[:, :, c] = np.where(
                    mask > 0,
                    0.5 * color[c] * 255 + 0.5 * overlay[:, :, c],
                    overlay[:, :, c]
                )
            axes[i + 3].imshow(overlay.astype(np.uint8))
            axes[i + 3].set_title(f'{class_name}', fontsize=10)
            axes[i + 3].axis('off')
    
    # Hide unused axes
    for i in range(len(masks) + 3, len(axes)):
        axes[i].axis('off')
    
    # Add caption
    fig.suptitle(f'Caption: "{caption}"', fontsize=10, style='italic')
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved visualization to {output_path}")


def load_freehand_data(freehand_mask_path: str) -> Dict:
    """Load the corresponding freehand data to get classes and token indices."""
    with open(freehand_mask_path, 'rb') as f:
        return pickle.load(f)


def collect_samples_with_freehand(
    data_dir: Path,
    freehand_mask_dir: Path,
    split: str = 'train'
) -> List[Dict]:
    """
    Collect samples that have corresponding freehand masks.
    We use the same classes from freehand data for consistency.
    """
    samples = []
    
    if split == 'train':
        image_dir = data_dir / 'train' / 'images'
        freehand_dir = freehand_mask_dir / 'train'
        
        # Iterate through shard folders
        for shard_folder in sorted(image_dir.iterdir()):
            if not shard_folder.is_dir():
                continue
            
            freehand_shard = freehand_dir / shard_folder.name
            if not freehand_shard.exists():
                continue
            
            for image_file in sorted(shard_folder.glob('*.jpg')):
                sample_id = image_file.stem
                freehand_mask_file = freehand_shard / f'{sample_id}.pkl'
                
                if freehand_mask_file.exists():
                    samples.append({
                        'image_path': str(image_file),
                        'freehand_mask_path': str(freehand_mask_file),
                        'sample_id': f'{shard_folder.name}/{sample_id}'
                    })
    
    elif split in ['val', 'test']:
        image_dir = data_dir / split / 'images'
        freehand_dir = freehand_mask_dir / split
        
        # Val/test images can be .jpg or .png
        image_files = list(image_dir.glob('*.jpg')) + list(image_dir.glob('*.png'))
        
        for image_file in sorted(image_files):
            sample_id = image_file.stem
            freehand_mask_file = freehand_dir / f'{sample_id}.pkl'
            
            if freehand_mask_file.exists():
                samples.append({
                    'image_path': str(image_file),
                    'freehand_mask_path': str(freehand_mask_file),
                    'sample_id': sample_id
                })
    
    return samples


def main():
    parser = argparse.ArgumentParser(
        description='Generate synthetic sketches and segmentation masks'
    )
    parser.add_argument('--mode', type=str, choices=['test', 'full'], default='test',
                       help='test: process few samples, full: process all')
    parser.add_argument('--num_samples', type=int, default=5,
                       help='Number of samples in test mode')
    parser.add_argument('--split', type=str, default='train',
                       choices=['train', 'val', 'test'],
                       help='Dataset split to process')
    parser.add_argument('--visualize', action='store_true',
                       help='Generate visualization images')
    parser.add_argument('--data_dir', type=str,
                       default=str(PROJECT_ROOT / 'fscoco-seg'),
                       help='Path to fscoco-seg dataset')
    parser.add_argument('--freehand_mask_dir', type=str,
                       default=str(PROJECT_ROOT / 'data' / 'attention_masks' / 'freehand'),
                       help='Path to freehand attention masks')
    parser.add_argument('--output_dir', type=str,
                       default=str(PROJECT_ROOT / 'data' / 'synthetic'),
                       help='Output directory for synthetic data')
    parser.add_argument('--viz_dir', type=str,
                       default=str(PROJECT_ROOT / 'data' / 'synthetic_viz'),
                       help='Output directory for visualizations')
    parser.add_argument('--sam_checkpoint', type=str, default=None,
                       help='Path to SAM checkpoint')
    parser.add_argument('--grounding_dino_checkpoint', type=str, default=None,
                       help='Path to GroundingDINO checkpoint')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use')
    parser.add_argument('--target_size', type=int, default=512,
                       help='Target image size after center crop')
    
    args = parser.parse_args()
    
    # Setup paths
    data_dir = Path(args.data_dir)
    freehand_mask_dir = Path(args.freehand_mask_dir)
    output_dir = Path(args.output_dir) / args.split
    viz_dir = Path(args.viz_dir) / args.split
    
    # Collect samples with freehand data
    print(f"Collecting samples from {data_dir}...")
    print(f"Using freehand masks from {freehand_mask_dir}...")
    samples = collect_samples_with_freehand(data_dir, freehand_mask_dir, args.split)
    print(f"Found {len(samples)} samples with freehand masks in {args.split} split")
    
    if not samples:
        print("No samples found! Make sure freehand masks have been generated.")
        return
    
    # Limit samples for test mode
    if args.mode == 'test':
        samples = samples[:args.num_samples]
        print(f"Test mode: processing {len(samples)} samples")
    
    # Initialize generators
    print("\nInitializing models...")
    sketch_generator = PiDiNetSketchGenerator(device=args.device)
    
    # Use GroundedSAMSegmenter for better, tighter segmentation
    try:
        segmenter = GroundedSAMSegmenter(
            sam_checkpoint=args.sam_checkpoint,
            grounding_dino_checkpoint=args.grounding_dino_checkpoint,
            device=args.device
        )
    except Exception as e:
        print(f"Failed to load GroundedSAMSegmenter: {e}")
        print("Falling back to SAMSegmenter with CLIP matching...")
        segmenter = SAMSegmenter(sam_checkpoint=args.sam_checkpoint, device=args.device)
    
    # Process samples
    print("\nProcessing samples...")
    results_summary = []
    
    for sample_info in tqdm(samples, desc="Generating synthetic data"):
        try:
            # Load freehand data to get classes and token indices
            freehand_data = load_freehand_data(sample_info['freehand_mask_path'])
            
            caption = freehand_data['caption']
            classes = freehand_data['classes']
            token_indices = freehand_data['token_indices']
            
            if not classes:
                print(f"Skipping {sample_info['sample_id']}: no classes found")
                continue
            
            # Determine output paths
            sample_id = sample_info['sample_id']
            
            # Handle viz path for sharded sample_id
            if args.visualize:
                if '/' in str(sample_id):
                    shard_folder, base_id = sample_id.rsplit('/', 1)
                    viz_shard_dir = viz_dir / shard_folder
                    viz_shard_dir.mkdir(parents=True, exist_ok=True)
                    viz_output = str(viz_shard_dir / f'{base_id}.png')
                else:
                    viz_output = str(viz_dir / f'{sample_id}.png')
            else:
                viz_output = None
            
            # Process
            result = process_single_sample(
                image_path=sample_info['image_path'],
                caption=caption,
                classes=classes,
                token_indices=token_indices,
                sketch_generator=sketch_generator,
                segmenter=segmenter,
                output_dir=output_dir,
                sample_id=sample_id,
                target_size=args.target_size,
                visualize=args.visualize,
                viz_output_path=viz_output
            )
            
            results_summary.append({
                'sample_id': sample_id,
                'caption': caption,
                'classes': classes,
                'num_masks': len([k for k, v in result['masks'][64].items() if v.sum() > 0])
            })
            
        except Exception as e:
            print(f"\nError processing {sample_info['sample_id']}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Print summary
    print("\n" + "=" * 60)
    print("PROCESSING SUMMARY")
    print("=" * 60)
    print(f"Processed: {len(results_summary)} / {len(samples)} samples")
    
    if results_summary:
        avg_masks = np.mean([r['num_masks'] for r in results_summary])
        print(f"Average segmented classes per sample: {avg_masks:.2f}")
        
        print("\nSample results:")
        for r in results_summary[:5]:
            print(f"  {r['sample_id']}: {r['caption']}")
            print(f"    -> Classes: {r['classes']}, Segmented: {r['num_masks']}")
    
    print(f"\nSynthetic data saved to: {output_dir}")
    print(f"  - Images: {output_dir / 'images'}")
    print(f"  - Sketches: {output_dir / 'sketches'}")
    print(f"  - Attention masks: {output_dir / 'attention_masks'}")
    
    if args.visualize:
        print(f"Visualizations saved to: {viz_dir}")
    
    print("\n" + "=" * 60)
    if args.mode == 'test':
        print("Test mode complete. Check the visualizations to verify quality.")
        print("To process the full dataset, run with --mode full")


if __name__ == '__main__':
    main()
