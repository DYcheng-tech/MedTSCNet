# MedTSCNet

A multimodal (vision + text) medical image segmentation model for chest X-ray analysis, with a focus on COVID-19 lung infection segmentation.

## Overview

MedTSCNet combines a **ConvNeXtV2** vision backbone with a **BERT** text encoder through cross-modal adapters, enabling radiology report-guided segmentation. The model is trained on chest X-ray datasets (QaTa-COV19 / MosMedData) using distributed multi-GPU training (PyTorch DDP).

## Directory Structure

```
Segment/
├── train_model.py              # Training entry point (DDP)
├── test_model.py               # Testing/evaluation entry point
├── model_checker.py            # Model verification utility
├── Makefile                    # Build/run automation
├── models/                     # Model architecture
│   ├── model.py                # Top-level MedSeg/MedTSCNet model
│   ├── encoder.py              # Vision-language encoder
│   ├── decoder.py              # Upsampling decoder
│   └── layers.py               # Custom layers (RFA, GuideAttn, etc.)
└── module/                     # Training infrastructure
    ├── args.py                 # Argument parsing
    ├── trainer.py              # Training loop, checkpointing
    ├── utils.py                # Optimizer, custom loss
    ├── logger.py               # Logging utilities
    └── dataset/                # Data loading and transforms
```

## Requirements

- Python 3.8+
- PyTorch
- MONAI
- HuggingFace Transformers
- einops
- torchmetrics
- colorama, termcolor, tqdm
- OpenCV, Pillow

Install dependencies:

```bash
pip install torch monai transformers einops torchmetrics colorama termcolor tqdm opencv-python pillow numpy
```

## Dataset

Datasets should be organized under a common data directory:

```
/data_dir/
 └── [dataset_name]/
      ├── img/              # CXR images (.png)
      ├── mask/             # Ground truth masks (.png)
      └── annotation.json   # Train/val/test splits with text annotations
```

Each sample in `annotation.json` follows this format:

```json
{
  "train": [
    {"Image": "filename.png", "Text": "radiology report text..."}
  ],
  "val": [...],
  "test": [...]
}
```

## Usage

### Training

```bash
# Train on QaTa-COV19
make train_QaTa-COV19 DATA_DIR=/path/to/data GPU_USE=0,1

# Train on MosMedData
make train_MosMedData DATA_DIR=/path/to/data GPU_USE=0,1

# Or directly with Python
CUDA_VISIBLE_DEVICES=0,1 python3 train_model.py \
    --epoch=100 --n_gpu=2 --lr=6e-4 --batch_size=64 \
    --dataset_name=QaTa-COV19 --seed=3396 --image_size=224
```

### Evaluation

```bash
# Test on QaTa-COV19
make test_QaTa-COV19

# Test on MosMedData
make test_MosMedData

# Or directly with Python
CUDA_VISIBLE_DEVICES=0 python3 test_model.py \
    --image_size=224 --batch_size=64 --dataset_name=QaTa-COV19
```

### Configurable Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `DATA_DIR` | `~/` | Root dataset directory |
| `BATCH_SIZE` | `64` | Training batch size |
| `EPOCHS` | `100` | Number of training epochs |
| `SEED` | `3396` | Random seed |
| `GPU_USE` | `6,7` | GPU device indices |
| `IMAGE_SIZE` | `224` | Input image resolution |

### Check Model Architecture

```bash
python3 model_checker.py
```

Runs a forward + backward pass on a single sample to verify gradients and model structure.

## License

MIT License. See [LICENSE](LICENSE) for details.

Copyright (c) 2025 Danyang Cheng
