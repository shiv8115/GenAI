import yaml
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

def load_config(config_path):
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

def create_sliding_windows(data, labels, window_size, overlap):
    windows = []
    window_labels = []
    step = window_size - overlap

    for i in range(0, len(data) - window_size + 1, step):
        window = data[i:i + window_size]
        label = labels[i + window_size // 2]
        windows.append(window)
        window_labels.append(label)

    return np.array(windows), np.array(window_labels)

def preprocess_wisdm_data(file_path):
    columns = ['user', 'activity', 'timestamp', 'x', 'y', 'z']
    data = pd.read_csv(file_path, header=None, names=columns, sep=',')

    data = data.dropna()
    data = data[data['z'] != 0]

    le = LabelEncoder()
    data['activity_encoded'] = le.fit_transform(data['activity'])

    features = data[['x', 'y', 'z']].values
    labels = data['activity_encoded'].values

    scaler = StandardScaler()
    features = scaler.fit_transform(features)

    return features, labels, le.classes_

def plot_confusion_matrix(y_true, y_pred, classes, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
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
    plt.plot(history['train_acc'], label='Train Acc')
    plt.plot(history['val_acc'], label='Val Acc')
    plt.title('Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_attention_weights(attention_weights, save_path):
    # Assuming attention_weights is (batch, nhead, seq_len, seq_len)
    avg_attention = attention_weights.mean(dim=1).mean(dim=0).cpu().numpy()
    plt.figure(figsize=(8, 6))
    plt.imshow(avg_attention, cmap='hot', interpolation='nearest')
    plt.title('Average Attention Weights')
    plt.colorbar()
    plt.savefig(save_path)
    plt.close()