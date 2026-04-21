import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import os
import argparse
from tqdm import tqdm

from model import get_model
from utils import load_config, add_noise, plot_reconstructions, plot_generated_samples, plot_latent_space, plot_training_history

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, choices=['denoising', 'vae'], default='denoising')
    args = parser.parse_args()

    config = load_config('config.yaml')

    os.makedirs(config['paths']['logs_dir'], exist_ok=True)
    os.makedirs(config['paths']['outputs_dir'], exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Data
    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = torchvision.datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = torchvision.datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=config['training']['batch_size'], shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=config['training']['batch_size'], shuffle=False)

    # Model
    model = get_model(args.model, config['model']['latent_dim']).to(device)
    optimizer = optim.Adam(model.parameters(), lr=config['training']['learning_rate'], weight_decay=config['training']['weight_decay'])

    history = {'train_loss': [], 'val_loss': []}
    if args.model == 'vae':
        history.update({'train_recon_loss': [], 'val_recon_loss': [], 'train_kl_loss': [], 'val_kl_loss': []})

    for epoch in range(config['training']['epochs']):
        model.train()
        train_loss = 0.0
        train_recon_loss = 0.0
        train_kl_loss = 0.0

        for images, _ in tqdm(train_loader, desc=f"Epoch {epoch+1} Training"):
            images = images.to(device)

            if args.model == 'denoising':
                noisy_images = add_noise(images, config['data']['noise_factor'])
                reconstructed, _ = model(noisy_images)
                loss = nn.MSELoss()(reconstructed, images)
            else:  # VAE
                reconstructed, mu, log_var, _ = model(images)
                loss, recon_loss, kl_loss = model.loss_function(reconstructed, images, mu, log_var)
                train_recon_loss += recon_loss.item()
                train_kl_loss += kl_loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # Validation
        model.eval()
        val_loss = 0.0
        val_recon_loss = 0.0
        val_kl_loss = 0.0

        with torch.no_grad():
            for images, _ in test_loader:
                images = images.to(device)

                if args.model == 'denoising':
                    noisy_images = add_noise(images, config['data']['noise_factor'])
                    reconstructed, _ = model(noisy_images)
                    loss = nn.MSELoss()(reconstructed, images)
                else:
                    reconstructed, mu, log_var, _ = model(images)
                    loss, recon_loss, kl_loss = model.loss_function(reconstructed, images, mu, log_var)
                    val_recon_loss += recon_loss.item()
                    val_kl_loss += kl_loss.item()

                val_loss += loss.item()

        history['train_loss'].append(train_loss / len(train_loader))
        history['val_loss'].append(val_loss / len(test_loader))

        if args.model == 'vae':
            history['train_recon_loss'].append(train_recon_loss / len(train_loader))
            history['val_recon_loss'].append(val_recon_loss / len(test_loader))
            history['train_kl_loss'].append(train_kl_loss / len(train_loader))
            history['val_kl_loss'].append(val_kl_loss / len(test_loader))

        print(f'Epoch {epoch+1}, Train Loss: {history["train_loss"][-1]:.4f}, Val Loss: {history["val_loss"][-1]:.4f}')

    # Save model
    torch.save(model.state_dict(), os.path.join(config['paths']['logs_dir'], f'{args.model}_model.pth'))

    # Generate visualizations
    model.eval()
    with torch.no_grad():
        test_images, test_labels = next(iter(test_loader))
        test_images = test_images.to(device)

        if args.model == 'denoising':
            noisy_images = add_noise(test_images, config['data']['noise_factor'])
            reconstructed, latent = model(noisy_images)
            plot_reconstructions(test_images, noisy_images, reconstructed,
                               os.path.join(config['paths']['outputs_dir'], 'reconstructions.png'))
        else:
            reconstructed, mu, log_var, latent = model(test_images)
            plot_generated_samples(reconstructed,
                                 os.path.join(config['paths']['outputs_dir'], 'generated_samples.png'))
            plot_latent_space(latent, test_labels,
                            os.path.join(config['paths']['outputs_dir'], 'latent_space.png'))

    plot_training_history(history, os.path.join(config['paths']['outputs_dir'], 'training_history.png'))

if __name__ == '__main__':
    main()