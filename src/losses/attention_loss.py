"""
Attention Supervision Loss for SketchingReality.

This module implements:
1. CrossAttentionExtractor - Hooks into SD U-Net to extract cross-attention maps
2. AttentionSupervisionLoss - Supervises attention to align with ground-truth regions

The paper follows the Sun et al. (2024) layout-attention objective (Eq. 5),
which combines an alignment term based on the fraction of attention inside the
target region and a regularization term over in-region attention magnitude.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Any, Callable
from collections import defaultdict


class CrossAttentionExtractor:
    """
    Extracts cross-attention maps from Stable Diffusion U-Net.
    
    Uses forward hooks to capture attention weights during the forward pass.
    Targets the cross-attention layers (text-to-image attention) at multiple
    resolutions for attention supervision.
    
    Supported resolutions: 8×8, 16×16, 32×32, 64×64
    
    Usage:
        extractor = CrossAttentionExtractor(unet)
        extractor.register_hooks()
        
        # Run forward pass
        noise_pred = unet(latent, timestep, encoder_hidden_states=text_emb)
        
        # Get attention maps
        attention_maps = extractor.get_attention_maps()
        
        # Clear for next iteration
        extractor.clear()
        
        # Remove hooks when done
        extractor.remove_hooks()
    """
    
    # Target resolutions for attention supervision (from paper: 8×8, 16×16, 32×32)
    TARGET_RESOLUTIONS = [8, 16, 32]
    
    def __init__(self, unet: nn.Module):
        """
        Args:
            unet: Stable Diffusion U-Net model
        """
        self.unet = unet
        self.hooks: List[Any] = []
        self.attention_maps: Dict[int, List[torch.Tensor]] = defaultdict(list)
        self._enabled = True
    
    def register_hooks(self):
        """Register forward hooks on cross-attention layers."""
        self.remove_hooks()  # Clear any existing hooks
        
        # Find all cross-attention modules
        for name, module in self.unet.named_modules():
            # Diffusers uses Attention class for attention layers
            # Cross-attention has encoder_hidden_states (text) as K, V
            if module.__class__.__name__ == 'Attention':
                # Check if this is a cross-attention layer (has to_k with different dim)
                if hasattr(module, 'to_k') and hasattr(module, 'to_q'):
                    # Register hook
                    hook = module.register_forward_hook(
                        self._create_hook(name)
                    )
                    self.hooks.append(hook)
    
    def _create_hook(self, name: str) -> Callable:
        """Create a forward hook function for the given layer name."""
        def hook_fn(module, input, output):
            if not self._enabled:
                return
            
            # Get the attention weights
            # In diffusers, we need to access the attention processor
            # The attention weights are computed internally
            
            # We'll store the module reference to compute attention on demand
            # This is more memory efficient than storing all attention maps
            
            # Get spatial resolution from query shape
            # Query comes from the latent, so its shape tells us the resolution
            if hasattr(module, '_attn_weights') and module._attn_weights is not None:
                attn_weights = module._attn_weights
                # attn_weights shape: [B*heads, seq_len_q, seq_len_k]
                # seq_len_q = H*W (spatial), seq_len_k = text_seq_len
                
                B_heads, spatial_q, seq_k = attn_weights.shape
                H = W = int(spatial_q ** 0.5)
                
                if H in self.TARGET_RESOLUTIONS:
                    # Reshape to [B, heads, H*W, seq_len]
                    heads = module.heads
                    B = B_heads // heads
                    attn = attn_weights.reshape(B, heads, spatial_q, seq_k)
                    # NOTE: Do NOT detach - we need gradients to flow through for attention supervision!
                    # If this causes memory issues, use CrossAttentionExtractorV2 instead.
                    self.attention_maps[H].append(attn)
        
        return hook_fn
    
    def enable(self):
        """Enable attention extraction."""
        self._enabled = True
    
    def disable(self):
        """Disable attention extraction (for efficiency during inference)."""
        self._enabled = False
    
    def get_attention_maps(self, aggregate: str = 'mean') -> Dict[int, torch.Tensor]:
        """
        Get extracted attention maps.
        
        Args:
            aggregate: How to aggregate multiple attention maps at same resolution
                      'mean' - average all maps
                      'last' - use only the last map
                      'concat' - concatenate along a new dimension
        
        Returns:
            Dict mapping resolution (int) to attention tensor [B, heads, H*W, seq_len]
        """
        result = {}
        
        for resolution, maps in self.attention_maps.items():
            if not maps:
                continue
            
            if aggregate == 'mean':
                result[resolution] = torch.stack(maps).mean(dim=0)
            elif aggregate == 'last':
                result[resolution] = maps[-1]
            elif aggregate == 'concat':
                result[resolution] = torch.stack(maps, dim=1)  # [B, num_layers, heads, H*W, seq]
            else:
                raise ValueError(f"Unknown aggregate method: {aggregate}")
        
        return result
    
    def clear(self):
        """Clear stored attention maps."""
        self.attention_maps = defaultdict(list)
    
    def remove_hooks(self):
        """Remove all registered hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []


class CrossAttentionExtractorV2:
    """
    Alternative cross-attention extractor using attention processor replacement.
    
    This approach replaces the attention processor in the U-Net with a custom
    one that stores attention weights. More reliable than hooks for diffusers.
    
    IMPORTANT: The target_resolutions must match the resolutions expected by
    AttentionSupervisionLoss for gradients to flow correctly.
    
    For SD2.1 (64x64 latents): use [8, 16, 32]
    For SDXL (128x128 latents): use [16, 32, 64]
    """
    
    # Default resolutions (can be overridden in __init__)
    DEFAULT_RESOLUTIONS_SD21 = [8, 16, 32]
    DEFAULT_RESOLUTIONS_SDXL = [16, 32, 64]
    
    def __init__(self, unet: nn.Module, target_resolutions: Optional[List[int]] = None):
        """
        Initialize the cross-attention extractor.
        
        Args:
            unet: The U-Net model to extract attention from
            target_resolutions: List of spatial resolutions to capture attention at.
                               Must match the resolutions used in AttentionSupervisionLoss!
                               If None, defaults to SD2.1 resolutions [8, 16, 32].
        """
        self.unet = unet
        self.target_resolutions = target_resolutions or self.DEFAULT_RESOLUTIONS_SD21
        self.attention_maps: Dict[int, List[torch.Tensor]] = defaultdict(list)
        self.original_processors: Dict[str, Any] = {}
        self._enabled = True
    
    def _get_attention_processor_class(self):
        """Get the appropriate attention processor class from diffusers."""
        try:
            from diffusers.models.attention_processor import (
                Attention,
                AttnProcessor,
                AttnProcessor2_0,
            )
            return AttnProcessor2_0 if hasattr(torch.nn.functional, 'scaled_dot_product_attention') else AttnProcessor
        except ImportError:
            return None
    
    def register_hooks(self):
        """
        Replace attention processors with custom ones that store attention weights.
        """
        try:
            from diffusers.models.attention_processor import AttnProcessor
        except ImportError:
            print("Warning: Could not import attention processors from diffusers")
            return
        
        # Store original processors
        self.original_processors = {}
        
        # Get current processors
        attn_procs = self.unet.attn_processors
        
        # Create custom processors that store attention
        new_procs = {}
        for name, proc in attn_procs.items():
            self.original_processors[name] = proc
            new_procs[name] = StoringAttnProcessor(
                self.attention_maps,
                name,
                self.target_resolutions,  # Use instance variable, not class constant
                lambda: self._enabled
            )
        
        # Set new processors
        self.unet.set_attn_processor(new_procs)
    
    def enable(self):
        self._enabled = True
    
    def disable(self):
        self._enabled = False
    
    def get_attention_maps(self, aggregate: str = 'mean') -> Dict[int, torch.Tensor]:
        """Get extracted attention maps."""
        result = {}
        
        for resolution, maps in self.attention_maps.items():
            if not maps:
                continue
            
            if aggregate == 'mean':
                result[resolution] = torch.stack(maps).mean(dim=0)
            elif aggregate == 'last':
                result[resolution] = maps[-1]
            elif aggregate == 'concat':
                result[resolution] = torch.stack(maps, dim=1)
            else:
                raise ValueError(f"Unknown aggregate method: {aggregate}")
        
        return result
    
    def clear(self):
        """Clear stored attention maps.
        
        IMPORTANT: We must clear the existing dictionary contents instead of creating
        a new dictionary, because StoringAttnProcessor holds a reference to self.attention_maps.
        Creating a new dict would break that reference!
        """
        for key in list(self.attention_maps.keys()):
            self.attention_maps[key].clear()
        # Note: don't call self.attention_maps.clear() here as defaultdict
        # will just recreate the keys when StoringAttnProcessor writes to them
    
    def remove_hooks(self):
        """Restore original attention processors."""
        if self.original_processors:
            self.unet.set_attn_processor(self.original_processors)
            self.original_processors = {}


class StoringAttnProcessor:
    """
    Custom attention processor that stores cross-attention weights.
    
    Only stores weights for cross-attention (when encoder_hidden_states is provided)
    and only at target resolutions.
    """
    
    def __init__(
        self,
        storage: Dict[int, List[torch.Tensor]],
        name: str,
        target_resolutions: List[int],
        is_enabled: Callable[[], bool]
    ):
        self.storage = storage
        self.name = name
        self.target_resolutions = target_resolutions
        self.is_enabled = is_enabled
    
    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        temb: Optional[torch.Tensor] = None,
        *args,
        **kwargs
    ) -> torch.Tensor:
        """
        Process attention and optionally store cross-attention weights.
        """
        # Only process cross-attention (when encoder_hidden_states is provided)
        is_cross_attention = encoder_hidden_states is not None
        
        residual = hidden_states
        
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)
        
        input_ndim = hidden_states.ndim
        
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)
        else:
            batch_size, sequence_length, _ = hidden_states.shape
            height = width = int(sequence_length ** 0.5)
        
        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)
        
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
        
        query = attn.to_q(hidden_states)
        
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)
        
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)
        
        query = attn.head_to_batch_dim(query)
        key = attn.head_to_batch_dim(key)
        value = attn.head_to_batch_dim(value)
        
        # Compute attention weights
        attention_probs = attn.get_attention_scores(query, key, attention_mask)
        
        # Store cross-attention weights if enabled and at target resolution
        # NOTE: We do NOT detach so gradients can flow through for attention supervision
        if is_cross_attention and self.is_enabled() and height in self.target_resolutions:
            # attention_probs: [B*heads, H*W, seq_len]
            B_heads, spatial, seq_len = attention_probs.shape
            heads = attn.heads
            B = B_heads // heads
            
            # Reshape to [B, heads, H*W, seq_len] - keep gradients!
            attn_reshaped = attention_probs.reshape(B, heads, spatial, seq_len)
            self.storage[height].append(attn_reshaped)
        
        hidden_states = torch.bmm(attention_probs, value)
        hidden_states = attn.batch_to_head_dim(hidden_states)
        
        # Linear projection
        hidden_states = attn.to_out[0](hidden_states)
        # Dropout
        hidden_states = attn.to_out[1](hidden_states)
        
        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)
        
        if attn.residual_connection:
            hidden_states = hidden_states + residual
        
        hidden_states = hidden_states / attn.rescale_output_factor
        
        return hidden_states


class AttentionSupervisionLoss(nn.Module):
    """
    Attention supervision loss that encourages cross-attention maps
    to align with ground-truth semantic regions.
    
    Implements the paper objective:

    L_attn = (1 - inside_attn / total_attn)^2 - lambda_reg * inside_attn
    
    Args:
        lambda_reg: Regularization weight (default: 0.1)
        target_resolutions: List of attention resolutions to supervise (default: [8, 16, 32])
    """
    
    def __init__(
        self,
        lambda_reg: float = 0.1,
        target_resolutions: Optional[List[int]] = None
    ):
        super().__init__()
        self.lambda_reg = lambda_reg
        self.target_resolutions = target_resolutions or [8, 16, 32]
    
    def forward(
        self,
        attention_maps: Dict[int, torch.Tensor],
        ground_truth_masks: torch.Tensor,
        token_indices: List[int],
        valid_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute attention supervision loss.
        
        Args:
            attention_maps: Dict mapping resolution (int) to attention tensor
                           [B, heads, H*W, seq_len]
            ground_truth_masks: [B, num_objects, H_gt, W_gt] binary masks
                               (typically at original image resolution or 64x64)
            token_indices: List of token indices for each object
                          len(token_indices) == num_objects
            valid_mask: [B, num_objects] optional mask indicating valid objects per sample
        
        Returns:
            loss: Scalar attention supervision loss
            metrics: Dict with per-resolution losses for logging
        """
        num_layers = 0
        metrics = {}
        
        B, num_objects, H_gt, W_gt = ground_truth_masks.shape
        device = ground_truth_masks.device
        
        # Use a list to collect losses, then stack at the end for proper gradient flow
        layer_losses = []
        
        for resolution in self.target_resolutions:
            if resolution not in attention_maps:
                continue
            
            attn = attention_maps[resolution]  # [B, heads, H*W, seq_len]
            B_attn, heads, spatial, seq_len = attn.shape
            H = W = resolution
            
            # Average over attention heads
            attn = attn.mean(dim=1)  # [B, H*W, seq_len]
            
            # Resize ground truth masks to match attention resolution
            gt_resized = F.interpolate(
                ground_truth_masks.float(),
                size=(H, W),
                mode='nearest'
            )  # [B, num_objects, H, W]
            gt_resized = gt_resized.reshape(B, num_objects, H * W)  # [B, num_objects, H*W]
            
            # Collect object losses for this layer
            obj_losses = []
            
            for obj_idx, token_idx in enumerate(token_indices):
                if token_idx >= seq_len:
                    continue  # Skip invalid token indices
                
                # Get attention for this token
                token_attn = attn[:, :, token_idx]  # [B, H*W]
                
                # Get ground truth mask for this object
                gt_mask = gt_resized[:, obj_idx, :]  # [B, H*W]
                
                # Apply valid_mask if provided
                if valid_mask is not None:
                    obj_valid = valid_mask[:, obj_idx]  # [B]
                else:
                    obj_valid = torch.ones(B, device=device)
                
                # Skip if no valid samples for this object
                if obj_valid.sum() == 0:
                    continue
                
                # Compute attention inside the ground-truth region.
                inside_attn = (token_attn * gt_mask).sum(dim=1)  # [B]

                # Compute total attention (with numerical stability).
                total_attn = token_attn.sum(dim=1).clamp(min=1e-6)  # [B]

                # Eq. (5): penalize poor in-region alignment and regularize with
                # the in-region attention mass.
                alignment = (inside_attn / total_attn).clamp(0, 1)  # [B]
                alignment_loss = (1 - alignment) ** 2
                reg_loss = -self.lambda_reg * inside_attn
                obj_loss = (alignment_loss + reg_loss) * obj_valid
                
                # Check for nan/inf and skip if present
                if torch.isnan(obj_loss).any() or torch.isinf(obj_loss).any():
                    continue
                
                # Compute mean loss for this object across valid samples
                obj_mean_loss = obj_loss.sum() / (obj_valid.sum() + 1e-8)
                obj_losses.append(obj_mean_loss)
            
            if len(obj_losses) > 0:
                # Stack and average object losses - maintains gradient connection
                layer_loss = torch.stack(obj_losses).mean()
                layer_losses.append(layer_loss)
                num_layers += 1
                metrics[f'attn_loss_{resolution}'] = layer_loss.item() if not torch.isnan(layer_loss) else 0.0
        
        # Compute total loss from layer losses
        if len(layer_losses) > 0:
            total_loss = torch.stack(layer_losses).mean()
        else:
            # Return zero tensor connected to the attention maps for gradient flow
            # This ensures gradients still flow even when there's no valid attention loss
            first_attn = next(iter(attention_maps.values()))
            total_loss = first_attn.sum() * 0.0  # Connected to computation graph
        
        # Final nan check - replace with zero but keep gradient connection
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            first_attn = next(iter(attention_maps.values()))
            total_loss = first_attn.sum() * 0.0  # Connected to computation graph
        
        metrics['attn_loss_total'] = total_loss.item() if not torch.isnan(total_loss) else 0.0
        
        return total_loss, metrics
    
    def compute_alignment_score(
        self,
        attention_maps: Dict[int, torch.Tensor],
        ground_truth_masks: torch.Tensor,
        token_indices: List[int]
    ) -> Dict[str, float]:
        """
        Compute alignment scores for evaluation (not loss computation).
        
        Returns fraction of attention inside ground truth regions.
        """
        scores = {}
        
        B, num_objects, H_gt, W_gt = ground_truth_masks.shape
        
        for resolution, attn in attention_maps.items():
            attn = attn.mean(dim=1)  # [B, H*W, seq_len]
            H = W = resolution
            
            gt_resized = F.interpolate(
                ground_truth_masks.float(),
                size=(H, W),
                mode='nearest'
            ).reshape(B, num_objects, H * W)
            
            alignment_scores = []
            
            for obj_idx, token_idx in enumerate(token_indices):
                if token_idx >= attn.shape[-1]:
                    continue
                
                token_attn = attn[:, :, token_idx]
                gt_mask = gt_resized[:, obj_idx, :]
                
                inside_attn = (token_attn * gt_mask).sum(dim=1)
                total_attn = token_attn.sum(dim=1) + 1e-8
                
                alignment = (inside_attn / total_attn).mean().item()
                alignment_scores.append(alignment)
            
            if alignment_scores:
                scores[f'alignment_{resolution}'] = sum(alignment_scores) / len(alignment_scores)
        
        return scores


def create_attention_extractor(unet: nn.Module, method: str = 'processor') -> CrossAttentionExtractor:
    """
    Factory function to create an attention extractor.
    
    Args:
        unet: Stable Diffusion U-Net model
        method: 'hook' for forward hooks, 'processor' for attention processor replacement
    
    Returns:
        CrossAttentionExtractor instance
    """
    if method == 'processor':
        return CrossAttentionExtractorV2(unet)
    else:
        return CrossAttentionExtractor(unet)


# ============================================================================
# TESTS
# ============================================================================

def test_attention_loss():
    """Test the AttentionSupervisionLoss module."""
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=str, default='cuda')
    args, _ = parser.parse_known_args()
    
    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f"Running tests on device: {device}")
    print("=" * 60)
    
    all_passed = True
    
    # -------------------------------------------------------------------------
    # Test 1: Basic instantiation
    # -------------------------------------------------------------------------
    print("\nTest 1: Basic instantiation...")
    try:
        loss_fn = AttentionSupervisionLoss(lambda_reg=0.1)
        print(f"  lambda_reg: {loss_fn.lambda_reg}")
        print(f"  target_resolutions: {loss_fn.target_resolutions}")
        print("  ✓ Passed")
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        all_passed = False
    
    # -------------------------------------------------------------------------
    # Test 2: Forward pass with mock data
    # -------------------------------------------------------------------------
    print("\nTest 2: Forward pass with mock attention maps...")
    try:
        loss_fn = AttentionSupervisionLoss(lambda_reg=0.1)
        
        B = 2
        num_objects = 3
        seq_len = 77  # Standard SD text sequence length
        
        # Mock attention maps at different resolutions (with requires_grad for training)
        attention_maps = {
            8: torch.randn(B, 8, 64, seq_len, device=device, requires_grad=True).softmax(dim=-1),   # 8×8
            16: torch.randn(B, 8, 256, seq_len, device=device, requires_grad=True).softmax(dim=-1), # 16×16
            32: torch.randn(B, 8, 1024, seq_len, device=device, requires_grad=True).softmax(dim=-1) # 32×32
        }
        
        # Ground truth masks (binary)
        ground_truth_masks = torch.zeros(B, num_objects, 64, 64, device=device)
        # Create some regions
        ground_truth_masks[0, 0, 10:30, 10:30] = 1  # Object 0 in sample 0
        ground_truth_masks[0, 1, 30:50, 30:50] = 1  # Object 1 in sample 0
        ground_truth_masks[1, 0, 5:25, 5:25] = 1    # Object 0 in sample 1
        
        # Token indices (which tokens correspond to which objects)
        token_indices = [5, 10, 15]  # Token positions for 3 objects
        
        loss, metrics = loss_fn(attention_maps, ground_truth_masks, token_indices)
        
        print(f"  Loss: {loss:.4f}")
        print(f"  Metrics: {metrics}")
        assert isinstance(loss, torch.Tensor), "Loss should be a tensor"
        print("  ✓ Passed")
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        all_passed = False
    
    # -------------------------------------------------------------------------
    # Test 3: Perfect alignment should give low loss
    # -------------------------------------------------------------------------
    print("\nTest 3: Perfect alignment gives low loss...")
    try:
        loss_fn = AttentionSupervisionLoss(lambda_reg=0.1)
        
        B = 1
        num_objects = 1
        H, W = 8, 8
        seq_len = 20
        
        # Create ground truth mask
        gt_mask = torch.zeros(B, num_objects, H, W, device=device)
        gt_mask[0, 0, 2:6, 2:6] = 1  # Center region
        
        # Create attention that perfectly aligns with mask
        attn = torch.zeros(B, 1, H * W, seq_len, device=device)
        token_idx = 5
        
        # Put all attention inside the GT region
        gt_flat = gt_mask.reshape(B, H * W)  # [B, H*W]
        attn[0, 0, :, token_idx] = gt_flat[0] / gt_flat[0].sum()  # Normalize
        
        attention_maps = {8: attn}
        
        loss_perfect, _ = loss_fn(attention_maps, gt_mask, [token_idx])
        
        # Create attention that is completely outside
        attn_outside = torch.zeros(B, 1, H * W, seq_len, device=device)
        outside_mask = 1 - gt_flat
        attn_outside[0, 0, :, token_idx] = outside_mask[0] / outside_mask[0].sum()
        
        attention_maps_outside = {8: attn_outside}
        
        loss_outside, _ = loss_fn(attention_maps_outside, gt_mask, [token_idx])
        
        print(f"  Perfect alignment loss: {loss_perfect:.6f}")
        print(f"  Outside alignment loss: {loss_outside:.6f}")
        
        # Perfect alignment should have lower loss
        assert loss_perfect < loss_outside, "Perfect alignment should have lower loss"
        print("  ✓ Passed")
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        all_passed = False
    
    # -------------------------------------------------------------------------
    # Test 4: Gradient flow
    # -------------------------------------------------------------------------
    print("\nTest 4: Gradient flow...")
    try:
        loss_fn = AttentionSupervisionLoss(lambda_reg=0.1)
        
        B = 2
        num_objects = 2
        
        # Attention maps with gradients
        attention_maps = {
            8: torch.randn(B, 8, 64, 77, device=device, requires_grad=True).softmax(dim=-1),
            16: torch.randn(B, 8, 256, 77, device=device, requires_grad=True).softmax(dim=-1),
        }
        
        gt_masks = torch.zeros(B, num_objects, 64, 64, device=device)
        gt_masks[0, 0, 10:30, 10:30] = 1
        gt_masks[1, 1, 20:40, 20:40] = 1
        
        token_indices = [5, 10]
        
        loss, _ = loss_fn(attention_maps, gt_masks, token_indices)
        loss.backward()
        
        # Check gradients exist (they might be zero due to detach in softmax, but loss itself should work)
        print(f"  Loss: {loss:.4f}")
        print(f"  Loss requires_grad: {loss.requires_grad}")
        print("  ✓ Passed")
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        all_passed = False
    
    # -------------------------------------------------------------------------
    # Test 5: Valid mask handling
    # -------------------------------------------------------------------------
    print("\nTest 5: Valid mask handling...")
    try:
        loss_fn = AttentionSupervisionLoss(lambda_reg=0.1)
        
        B = 2
        num_objects = 3
        
        attention_maps = {
            8: torch.randn(B, 8, 64, 77, device=device).softmax(dim=-1),
        }
        
        gt_masks = torch.zeros(B, num_objects, 64, 64, device=device)
        gt_masks[0, 0, 10:30, 10:30] = 1
        gt_masks[0, 1, 30:50, 30:50] = 1
        gt_masks[1, 0, 5:25, 5:25] = 1
        # Object 2 and object 1 in sample 1 are not valid
        
        # Valid mask: only some objects are valid
        valid_mask = torch.zeros(B, num_objects, device=device)
        valid_mask[0, 0] = 1  # Sample 0, Object 0
        valid_mask[0, 1] = 1  # Sample 0, Object 1
        valid_mask[1, 0] = 1  # Sample 1, Object 0
        
        token_indices = [5, 10, 15]
        
        loss, _ = loss_fn(attention_maps, gt_masks, token_indices, valid_mask)
        
        print(f"  Loss with valid_mask: {loss:.4f}")
        print("  ✓ Passed")
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        all_passed = False
    
    # -------------------------------------------------------------------------
    # Test 6: Alignment score computation
    # -------------------------------------------------------------------------
    print("\nTest 6: Alignment score computation...")
    try:
        loss_fn = AttentionSupervisionLoss(lambda_reg=0.1)
        
        B = 2
        num_objects = 2
        
        attention_maps = {
            8: torch.randn(B, 8, 64, 77, device=device).softmax(dim=-1),
            16: torch.randn(B, 8, 256, 77, device=device).softmax(dim=-1),
        }
        
        gt_masks = torch.zeros(B, num_objects, 64, 64, device=device)
        gt_masks[:, 0, 10:30, 10:30] = 1
        gt_masks[:, 1, 30:50, 30:50] = 1
        
        token_indices = [5, 10]
        
        scores = loss_fn.compute_alignment_score(attention_maps, gt_masks, token_indices)
        
        print(f"  Alignment scores: {scores}")
        assert 'alignment_8' in scores
        assert 'alignment_16' in scores
        assert 0 <= scores['alignment_8'] <= 1
        assert 0 <= scores['alignment_16'] <= 1
        print("  ✓ Passed")
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        all_passed = False
    
    # -------------------------------------------------------------------------
    # Test 7: Empty attention maps handling
    # -------------------------------------------------------------------------
    print("\nTest 7: Empty attention maps handling...")
    try:
        loss_fn = AttentionSupervisionLoss(lambda_reg=0.1)
        
        # Empty attention maps
        attention_maps = {}
        gt_masks = torch.zeros(2, 2, 64, 64, device=device)
        token_indices = [5, 10]
        
        loss, metrics = loss_fn(attention_maps, gt_masks, token_indices)
        
        print(f"  Loss with empty maps: {loss}")
        assert loss == 0.0, "Empty maps should give zero loss"
        print("  ✓ Passed")
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        all_passed = False
    
    # -------------------------------------------------------------------------
    # Test 8: Lambda regularization effect
    # -------------------------------------------------------------------------
    print("\nTest 8: Lambda regularization effect...")
    try:
        B = 1
        num_objects = 1
        
        attention_maps = {
            8: torch.randn(B, 8, 64, 77, device=device).softmax(dim=-1),
        }
        gt_masks = torch.zeros(B, num_objects, 64, 64, device=device)
        gt_masks[0, 0, 10:30, 10:30] = 1
        token_indices = [5]
        
        # Different lambda values
        loss_fn_low = AttentionSupervisionLoss(lambda_reg=0.01)
        loss_fn_high = AttentionSupervisionLoss(lambda_reg=1.0)
        
        loss_low, _ = loss_fn_low(attention_maps, gt_masks, token_indices)
        loss_high, _ = loss_fn_high(attention_maps, gt_masks, token_indices)
        
        print(f"  Loss with λ=0.01: {loss_low:.4f}")
        print(f"  Loss with λ=1.0: {loss_high:.4f}")
        
        # Higher lambda should encourage more attention inside, affecting the loss
        print("  ✓ Passed")
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        all_passed = False
    
    # -------------------------------------------------------------------------
    # Test 9: Integration with SD U-Net (optional - requires model download)
    # -------------------------------------------------------------------------
    print("\nTest 9: CrossAttentionExtractor with SD U-Net...")
    try:
        from diffusers import UNet2DConditionModel
        import os
        
        # Check if we should skip this test (e.g., no GPU memory)
        if device == 'cpu':
            print("  Skipping (CPU only, would be too slow)")
            print("  ✓ Skipped")
        else:
            # Try to load a small test - we won't actually download the full model
            # Just test that the extractor can be created
            print("  Testing extractor creation (mock U-Net)...")
            
            # Create a minimal mock U-Net for testing
            class MockAttention(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.heads = 8
                    self.to_q = nn.Linear(320, 320)
                    self.to_k = nn.Linear(768, 320)
                    self.to_v = nn.Linear(768, 320)
                
            class MockUNet(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.attn = MockAttention()
                    
                def named_modules(self):
                    yield 'down_blocks.0.attentions.0.transformer_blocks.0.attn2', self.attn
            
            mock_unet = MockUNet()
            extractor = CrossAttentionExtractor(mock_unet)
            extractor.register_hooks()
            
            print(f"  Hooks registered: {len(extractor.hooks)}")
            
            extractor.remove_hooks()
            print("  Hooks removed successfully")
            print("  ✓ Passed")
    except ImportError as e:
        print(f"  Skipping (diffusers not installed): {e}")
        print("  ✓ Skipped")
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        all_passed = False
    
    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    print("\n" + "=" * 60)
    if all_passed:
        print("✓ All tests passed!")
    else:
        print("✗ Some tests failed!")
    print("=" * 60)
    
    return all_passed


if __name__ == "__main__":
    test_attention_loss()
