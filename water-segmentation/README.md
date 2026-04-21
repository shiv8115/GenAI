# Water Body Segmentation

This experiment implements a U-Net model for segmenting water bodies in satellite images.

## Setup

1. Install dependencies:
```bash
pip install torch torchvision segmentation-models-pytorch albumentations opencv-python
```

2. Download a water segmentation dataset (e.g., from Kaggle or public sources).

## Usage

1. Prepare dataset in `data/` directory with images and masks
2. Run training:
```bash
python train.py
```

## Dataset

- Images: RGB satellite/aerial images
- Masks: Binary masks where water pixels are 1, others 0

## Model

- U-Net architecture for semantic segmentation
- Dice loss for training
- IoU and pixel accuracy for evaluation