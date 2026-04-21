import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.model_selection import train_test_split
from utils import preprocess_wisdm_data, create_sliding_windows

class HARTransformerDataset(Dataset):
    def __init__(self, windows, labels):
        self.windows = windows
        self.labels = labels

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        window = self.windows[idx]  # (seq_len, features)
        label = self.labels[idx]
        return torch.FloatTensor(window), torch.LongTensor([label])

def get_data_loaders(config):
    data_path = f"{config['paths']['data_dir']}/WISDM_ar_v1.1_raw.txt"

    features, labels, classes = preprocess_wisdm_data(data_path)
    windows, window_labels = create_sliding_windows(
        features, labels, config['data']['window_size'], config['data']['overlap']
    )

    X_train, X_temp, y_train, y_temp = train_test_split(
        windows, window_labels, test_size=1-config['data']['train_split'], random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=config['data']['val_split']/(1-config['data']['train_split']), random_state=42
    )

    train_dataset = HARTransformerDataset(X_train, y_train)
    val_dataset = HARTransformerDataset(X_val, y_val)
    test_dataset = HARTransformerDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=config['training']['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['training']['batch_size'], shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config['training']['batch_size'], shuffle=False)

    return train_loader, val_loader, test_loader, classes