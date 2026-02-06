import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        
        # Layer 1: Conv 25 filters, 12x12, stride 2, no padding
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=25, kernel_size=12, stride=2, padding=0)
        
        # Layer 2: Conv 64 filters, 5x5, stride 1, padding 'same' (padding=2 for 5x5 kernel)
        self.conv2 = nn.Conv2d(in_channels=25, out_channels=64, kernel_size=5, stride=1, padding=2)
        
        # Max Pooling 2x2
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Fully Connected Layers
        # 64 channels * 4 * 4 spatial dimension = 1024
        self.fc1 = nn.Linear(64 * 4 * 4, 1024)
        
        # Dropout
        self.dropout = nn.Dropout(p=0.2)
        
        # Output Layer
        self.fc2 = nn.Linear(1024, 10)
        
        # Custom Initialization
        self._initialize_weights()

    def _initialize_weights(self):
        """
        Manual initialization as per assignment reqs:
        - Weights: Gaussian (mean=0, var=0.0025 -> std=0.05)
        - Biases: Constant 0.1
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.05)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.1)

    def forward(self, x):
        # Layer 1 + ReLU
        x = F.relu(self.conv1(x))
        
        # Layer 2 + ReLU
        x = F.relu(self.conv2(x))
        
        # Max Pool
        x = self.pool(x)
        
        # Flatten (Flatten starts from dimension 1, keeping batch dim)
        x = torch.flatten(x, 1)
        
        # FC1 + ReLU
        x = F.relu(self.fc1(x))
        
        # Dropout
        x = self.dropout(x)
        
        # FC2 (No Softmax here! CrossEntropyLoss includes Softmax internally)
        x = self.fc2(x)
        
        return x
