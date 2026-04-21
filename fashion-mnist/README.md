# Fashion MNIST Experiments

This experiment implements denoising and variational autoencoders for generative modeling of fashion images.

## Setup

1. Install dependencies:
```bash
pip install torch torchvision numpy matplotlib scikit-learn
```

## Usage

1. Train denoising autoencoder:
```bash
python train.py --model denoising
```

2. Train variational autoencoder:
```bash
python train.py --model vae
```

## Models

- Convolutional Denoising Autoencoder
- Convolutional Variational Autoencoder with reparameterization trick

## Output

- Reconstruction loss curves
- Generated image samples
- Latent space visualizations