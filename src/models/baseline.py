import torch
import torch.nn as nn
from torchvision import models

class BaselineCNN(nn.Module):
    """
    A strong baseline CNN (ResNet50 or Xception) for single-frame deepfake detection.
    Pre-trained on ImageNet.
    """
    def __init__(self, num_classes=1, backbone='resnet50', pretrained=True):
        super(BaselineCNN, self).__init__()
        
        if backbone == 'resnet50':
            # Use torchvision's ResNet50
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            self.model = models.resnet50(weights=weights)
            
            # Replace final classification layer for binary output
            num_ftrs = self.model.fc.in_features
            self.model.fc = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(num_ftrs, num_classes),
                nn.Sigmoid() # Use Sigmoid for binary classification (Real vs Fake)
            )
        elif backbone == 'efficientnet_b0':
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            self.model = models.efficientnet_b0(weights=weights)
            num_ftrs = self.model.classifier[1].in_features
            self.model.classifier[1] = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(num_ftrs, num_classes),
                nn.Sigmoid()
            )
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

    def forward(self, x):
        """
        Forward pass.
        Args:
            x (Tensor): Batch of frame images (B, C, H, W).
        Returns:
            Tensor: Probabilities shape (B, 1) mapping to Fake=1, Real=0.
        """
        return self.model(x)

if __name__ == "__main__":
    # Quick test instantiate
    model = BaselineCNN(backbone='efficientnet_b0')
    dummy_input = torch.randn(4, 3, 224, 224) # Batch of 4 images
    out = model(dummy_input)
    print(f"Output shape: {out.shape}")
