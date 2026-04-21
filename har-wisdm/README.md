# Human Activity Recognition using WISDM Dataset

This experiment implements a Convolutional Neural Network (CNN) for classifying human activities from accelerometer data using the WISDM dataset.

## Setup

1. Install dependencies:
```bash
pip install torch torchvision numpy pandas matplotlib scikit-learn
```

2. Download the WISDM dataset from [WISDM website](http://www.cis.fordham.edu/wisdm/dataset.php) or use the provided script.

## Usage

1. Run the training script:
```bash
python train.py
```

2. View results in the `outputs/` directory.

## Dataset

- Source: WISDM (Wireless Sensor Data Mining)
- Activities: Walking, Jogging, Sitting, Standing, etc.
- Features: Accelerometer readings (x, y, z axes)

## Model

- CNN architecture for sequence classification
- Input: Windowed accelerometer data
- Output: Activity class probabilities