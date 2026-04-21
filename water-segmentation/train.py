import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import logging
from tqdm import tqdm
import yaml

from model import get_unet_model
from data_loader import get_data_loaders
from utils import load_config, dice_loss, iou_score, pixel_accuracy, visualize_predictions, plot_training_history

def setup_logging(log_dir):
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        filename=os.path.join(log_dir, 'training.log'),
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

def train_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    running_iou = 0.0

    for images, masks in tqdm(train_loader, desc="Training"):
        images, masks = images.to(device), masks.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        running_iou += iou_score(outputs, masks).item()

    epoch_loss = running_loss / len(train_loader)
    epoch_iou = running_iou / len(train_loader)
    return epoch_loss, epoch_iou

def validate_epoch(model, val_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    running_iou = 0.0

    with torch.no_grad():
        for images, masks in tqdm(val_loader, desc="Validating"):
            images, masks = images.to(device), masks.to(device)

            outputs = model(images)
            loss = criterion(outputs, masks)

            running_loss += loss.item()
            running_iou += iou_score(outputs, masks).item()

    epoch_loss = running_loss / len(val_loader)
    epoch_iou = running_iou / len(val_loader)
    return epoch_loss, epoch_iou

def main():
    config = load_config('config.yaml')

    # Setup directories
    os.makedirs(config['paths']['logs_dir'], exist_ok=True)
    os.makedirs(config['paths']['outputs_dir'], exist_ok=True)

    setup_logging(config['paths']['logs_dir'])

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Using device: {device}')

    # Data
    train_loader, val_loader, test_loader = get_data_loaders(config)

    # Model
    model = get_unet_model(config).to(device)

    # Loss and optimizer
    criterion = dice_loss
    optimizer = optim.Adam(model.parameters(), lr=config['training']['learning_rate'], weight_decay=config['training']['weight_decay'])

    # Training loop
    best_val_iou = 0.0
    patience_counter = 0
    history = {'train_loss': [], 'val_loss': [], 'train_iou': [], 'val_iou': []}

    for epoch in range(config['training']['epochs']):
        logging.info(f'Epoch {epoch+1}/{config["training"]["epochs"]}')

        train_loss, train_iou = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_iou = validate_epoch(model, val_loader, criterion, device)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_iou'].append(train_iou)
        history['val_iou'].append(val_iou)

        logging.info('.4f')
        logging.info('.4f')

        # Save best model
        if val_iou > best_val_iou:
            best_val_iou = val_iou
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(config['paths']['logs_dir'], 'best_model.pth'))
        else:
            patience_counter += 1

        if patience_counter >= config['training']['patience']:
            logging.info('Early stopping triggered')
            break

    # Load best model and evaluate
    model.load_state_dict(torch.load(os.path.join(config['paths']['logs_dir'], 'best_model.pth')))
    test_loss, test_iou = validate_epoch(model, test_loader, criterion, device)
    logging.info('.4f')

    # Visualize predictions
    model.eval()
    images, masks = next(iter(test_loader))
    images, masks = images.to(device), masks.to(device)
    with torch.no_grad():
        preds = model(images)
    visualize_predictions(images, masks, preds, os.path.join(config['paths']['outputs_dir'], 'predictions.png'))

    plot_training_history(history, os.path.join(config['paths']['outputs_dir'], 'training_history.png'))

if __name__ == '__main__':
    main()