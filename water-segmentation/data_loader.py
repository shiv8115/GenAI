import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import albumentations as A

class WaterSegmentationDataset(Dataset):
    def __init__(self, image_paths, mask_paths, transform=None):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = cv2.imread(self.image_paths[idx])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)
        mask = mask / 255.0  # Normalize to 0-1

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        # Convert to tensors
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        mask = torch.from_numpy(mask).unsqueeze(0).float()

        return image, mask

def get_data_loaders(config):
    image_dir = config['data']['image_dir']
    mask_dir = config['data']['mask_dir']

    # Get file paths
    image_files = sorted([os.path.join(image_dir, f) for f in os.listdir(image_dir) if f.endswith('.jpg') or f.endswith('.png')])
    mask_files = sorted([os.path.join(mask_dir, f) for f in os.listdir(mask_dir) if f.endswith('.jpg') or f.endswith('.png')])

    # Split data
    train_images, temp_images, train_masks, temp_masks = train_test_split(
        image_files, mask_files, test_size=1-config['data']['train_split'], random_state=42
    )
    val_images, test_images, val_masks, test_masks = train_test_split(
        temp_images, temp_masks, test_size=config['data']['val_split']/(1-config['data']['train_split']), random_state=42
    )

    # Define transforms
    train_transform = A.Compose([
        A.Resize(config['data']['image_size'], config['data']['image_size']),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=30, p=0.5),
        A.RandomBrightnessContrast(p=0.2),
    ])

    val_transform = A.Compose([
        A.Resize(config['data']['image_size'], config['data']['image_size']),
    ])

    train_dataset = WaterSegmentationDataset(train_images, train_masks, transform=train_transform)
    val_dataset = WaterSegmentationDataset(val_images, val_masks, transform=val_transform)
    test_dataset = WaterSegmentationDataset(test_images, test_masks, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=config['training']['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['training']['batch_size'], shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config['training']['batch_size'], shuffle=False)

    return train_loader, val_loader, test_loader