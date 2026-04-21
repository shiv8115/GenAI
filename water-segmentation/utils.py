import os
import yaml
import numpy as np
import cv2
from sklearn.metrics import jaccard_score
import matplotlib.pyplot as plt

def load_config(config_path):
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

def dice_loss(pred, target, smooth=1e-6):
    pred = pred.contiguous()
    target = target.contiguous()
    intersection = (pred * target).sum(dim=2).sum(dim=2)
    loss = (1 - ((2. * intersection + smooth) / (pred.sum(dim=2).sum(dim=2) + target.sum(dim=2).sum(dim=2) + smooth)))
    return loss.mean()

def iou_score(pred, target):
    pred = pred > 0.5
    target = target > 0.5
    intersection = (pred & target).sum()
    union = (pred | target).sum()
    return intersection / union if union > 0 else 0

def pixel_accuracy(pred, target):
    pred = pred > 0.5
    target = target > 0.5
    correct = (pred == target).sum()
    total = target.numel()
    return correct / total

def visualize_predictions(images, masks, preds, save_path, num_samples=4):
    fig, axes = plt.subplots(num_samples, 3, figsize=(15, 5*num_samples))
    for i in range(num_samples):
        axes[i, 0].imshow(images[i].permute(1, 2, 0).cpu().numpy())
        axes[i, 0].set_title('Image')
        axes[i, 1].imshow(masks[i].squeeze().cpu().numpy(), cmap='gray')
        axes[i, 1].set_title('Ground Truth')
        axes[i, 2].imshow(preds[i].squeeze().cpu().numpy(), cmap='gray')
        axes[i, 2].set_title('Prediction')
    plt.tight_layout()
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
    plt.subplot(1, 2, 2)
    plt.plot(history['train_iou'], label='Train IoU')
    plt.plot(history['val_iou'], label='Val IoU')
    plt.title('IoU')
    plt.xlabel('Epoch')
    plt.ylabel('IoU')
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()