import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.model_selection import train_test_split
from utils import preprocess_wisdm_data, create_sliding_windows

class WISDMDataset(Dataset):
    def __init__(self, data_path, window_size=128, overlap=64, transform=None):
        self.features, self.labels, self.classes = preprocess_wisdm_data(data_path)
        self.windows, self.window_labels = create_sliding_windows(
            self.features, self.labels, window_size, overlap
        )
        self.transform = transform

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        window = self.windows[idx]
        label = self.window_labels[idx]

        # Reshape for CNN: (channels, sequence_length)
        window = window.T  # (3, window_size)

        if self.transform:
            window = self.transform(window)

        return torch.FloatTensor(window), torch.LongTensor([label])

def get_data_loaders(config):
    # Note: You'll need to download the dataset manually or implement download
    data_path = f"{config['paths']['data_dir']}/WISDM_ar_v1.1_raw.txt"

    dataset = WISDMDataset(
        data_path,
        window_size=config['data']['window_size'],
        overlap=config['data']['overlap']
    )

    # Split data
    train_size = int(config['data']['train_split'] * len(dataset))
    val_size = int(config['data']['val_split'] * len(dataset))
    test_size = len(dataset) - train_size - val_size

    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size, test_size]
    )

    train_loader = DataLoader(train_dataset, batch_size=config['training']['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['training']['batch_size'], shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config['training']['batch_size'], shuffle=False)

    return train_loader, val_loader, test_loader, dataset.classes