#!/usr/bin/env python3
"""
Launch script for SketchingReality training.

Usage:
    python scripts/train.py [OPTIONS]

Examples:
    # Basic training
    python scripts/train.py --data_root data/organized --output_dir outputs/exp1
    
    # Resume training
    python scripts/train.py --resume outputs/exp1/checkpoint_latest.pt
    
    # With custom hyperparameters
    python scripts/train.py --batch_size 8 --learning_rate 2e-5 --num_iterations 10000
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.trainer import main

if __name__ == "__main__":
    main()
