import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision.utils import make_grid

def load_config(config_path):
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

def add_noise(images, noise_factor=0.5):
    noisy_images = images + noise_factor * torch.randn_like(images)
    return torch.clamp(noisy_images, 0., 1.)

def plot_reconstructions(original, noisy, reconstructed, save_path, num_images=10):
    fig, axes = plt.subplots(3, num_images, figsize=(15, 5))

    for i in range(num_images):
        axes[0, i].imshow(original[i].squeeze().cpu().numpy(), cmap='gray')
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_title('Original')

        axes[1, i].imshow(noisy[i].squeeze().cpu().numpy(), cmap='gray')
        axes[1, i].axis('off')
        if i == 0:
            axes[1, i].set_title('Noisy')

        axes[2, i].imshow(reconstructed[i].squeeze().cpu().numpy(), cmap='gray')
        axes[2, i].axis('off')
        if i == 0:
            axes[2, i].set_title('Reconstructed')

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_generated_samples(generated_images, save_path):
    grid = make_grid(generated_images[:16], nrow=4, normalize=True)
    plt.figure(figsize=(8, 8))
    plt.imshow(grid.permute(1, 2, 0).cpu().numpy())
    plt.axis('off')
    plt.title('Generated Samples')
    plt.savefig(save_path)
    plt.close()

def plot_latent_space(latent_vectors, labels, save_path):
    latent_vectors = latent_vectors.cpu().numpy()
    labels = labels.cpu().numpy()

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(latent_vectors[:, 0], latent_vectors[:, 1], c=labels, cmap='tab10', alpha=0.6)
    plt.colorbar(scatter)
    plt.title('Latent Space Visualization')
    plt.xlabel('Latent Dim 1')
    plt.ylabel('Latent Dim 2')
    plt.savefig(save_path)
    plt.close()

def plot_training_history(history, save_path):
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    if 'train_recon_loss' in history:
        plt.subplot(1, 2, 2)
        plt.plot(history['train_recon_loss'], label='Train Recon Loss')
        plt.plot(history['val_recon_loss'], label='Val Recon Loss')
        plt.title('Reconstruction Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()