import torch
import torch.nn as nn
from torchvision import models

class SpatioTemporalModel(nn.Module):
    """
    CNN + LSTM architecture for deepfake detection.
    The CNN extracts spatial features from each frame.
    The LSTM learns temporal relationships across the sequence of frames.
    """
    def __init__(self, num_classes=1, lstm_hidden_size=256, lstm_layers=1, backbone='efficientnet_b0'):
        super(SpatioTemporalModel, self).__init__()
        
        self.lstm_hidden_size = lstm_hidden_size
        
        # 1. Spatial Feature Extractor (CNN)
        if backbone == 'efficientnet_b0':
            cnn = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
            # Remove the classification head
            modules = list(cnn.children())[:-1] 
            self.feature_extractor = nn.Sequential(*modules)
            # EfficientNet B0 outputs 1280 features
            cnn_out_dim = 1280
        elif backbone == 'resnet50':
            cnn = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            modules = list(cnn.children())[:-1]
            self.feature_extractor = nn.Sequential(*modules)
            # ResNet50 outputs 2048 features
            cnn_out_dim = 2048
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        # Freeze the CNN layers to prevent overfitting on small datasets
        # Unfreeze later for fine-tuning if needed
        for param in self.feature_extractor.parameters():
            param.requires_grad = False

        # 2. Temporal Sequence Modeler (LSTM)
        self.lstm = nn.LSTM(
            input_size=cnn_out_dim,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=False
        )

        # 3. Final Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(lstm_hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        Forward pass.
        Args:
            x (Tensor): Batch of video sequences (B, SeqLen, C, H, W).
        Returns:
            Tensor: Prediction probabilities (B, 1).
        """
        batch_size, seq_len, c, h, w = x.shape
        
        # Reshape to treat each frame as an independent image for the CNN
        # Shape: (B * SeqLen, C, H, W)
        c_in = x.view(batch_size * seq_len, c, h, w)
        
        # Extract features
        # expected shape: (B * SeqLen, cnn_out_dim, 1, 1)
        cnn_out = self.feature_extractor(c_in)
        
        # Flatten features
        # Shape: (B * SeqLen, cnn_out_dim)
        cnn_out = cnn_out.view(cnn_out.size(0), -1) 
        
        # Reshape back to sequence for LSTM
        # Shape: (B, SeqLen, cnn_out_dim)
        lstm_in = cnn_out.view(batch_size, seq_len, -1)
        
        # Pass through LSTM
        # lstm_out shape: (B, SeqLen, lstm_hidden_size)
        lstm_out, (hidden_state, cell_state) = self.lstm(lstm_in)
        
        # Use the hidden state of the last time step for classification
        # hidden_state shape: (num_layers, B, lstm_hidden_size)
        last_hidden = hidden_state[-1] # take top layer hidden state
        
        # Classify
        out = self.classifier(last_hidden)
        
        return out

if __name__ == "__main__":
    # Quick Test
    model = SpatioTemporalModel(backbone='efficientnet_b0')
    dummy_input = torch.randn(2, 15, 3, 224, 224) # Batch size 2, 15 frames per video
    out = model(dummy_input)
    print(f"Output shape (B, 1): {out.shape}")
