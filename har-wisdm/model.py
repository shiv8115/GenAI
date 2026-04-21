import torch
import torch.nn as nn
import torch.nn.functional as F

class HAR_CNN(nn.Module):
    def __init__(self, input_channels, num_classes, conv_layers, fc_layers):
        super(HAR_CNN, self).__init__()

        # Convolutional layers
        self.conv_layers = nn.ModuleList()
        in_channels = input_channels
        for layer_config in conv_layers:
            self.conv_layers.append(
                nn.Conv1d(in_channels, layer_config['out_channels'],
                         layer_config['kernel_size'], layer_config['stride'])
            )
            in_channels = layer_config['out_channels']

        # Fully connected layers
        self.fc_layers = nn.ModuleList()
        in_features = in_channels * (128 // (2 ** len(conv_layers)))  # Assuming pooling halves size
        for layer_config in fc_layers:
            self.fc_layers.append(nn.Linear(in_features, layer_config['out_features']))
            in_features = layer_config['out_features']

        self.output_layer = nn.Linear(in_features, num_classes)

        self.dropout = nn.Dropout(0.5)
        self.pool = nn.MaxPool1d(2)

    def forward(self, x):
        # x shape: (batch, channels, seq_len)

        # Conv blocks
        for conv in self.conv_layers:
            x = F.relu(conv(x))
            x = self.pool(x)
            x = self.dropout(x)

        # Flatten
        x = x.view(x.size(0), -1)

        # FC layers
        for fc in self.fc_layers:
            x = F.relu(fc(x))
            x = self.dropout(x)

        x = self.output_layer(x)
        return x