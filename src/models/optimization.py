import torch
import torch.nn as nn
import os
import argparse
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.models.spatio_temporal import SpatioTemporalModel

def quantize_model(model_path, output_path, backbone='efficientnet_b0'):
    """
    Applies Dynamic Quantization to the trained Spatio-Temporal PyTorch model.
    This reduces the model footprint and increases inference speed on CPU platforms.
    """
    print(f"Loading Spatio-Temporal model from {model_path}...")
    
    # Initialize unquantized model
    model = SpatioTemporalModel(backbone=backbone)
    
    # We load onto CPU for dynamic quantization
    # Note: PyTorch dynamic quantization is mainly optimized for CPU deployment
    device = torch.device('cpu') 
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        print(f"Warning: {model_path} not found. Proceeding with dummy weights for demonstration.")
        
    model.eval()
    
    print("Applying dynamic quantization to nn.Linear and nn.LSTM layers...")
    
    # Quantize the dynamic components (Linear and LSTM layers)
    quantized_model = torch.quantization.quantize_dynamic(
        model, 
        {nn.LSTM, nn.Linear}, 
        dtype=torch.qint8
    )
    
    # Check model sizes
    def print_size_of_model(m, label):
        torch.save(m.state_dict(), "temp.p")
        size = os.path.getsize("temp.p") / 1e6
        print(f"Size of {label} (MB): {size:.2f}")
        os.remove('temp.p')
    
    print_size_of_model(model, "original model")
    print_size_of_model(quantized_model, "quantized model")
    
    # Save optimized model
    torch.save(quantized_model.state_dict(), output_path)
    print(f"Quantized model saved to {output_path}")
    
    return quantized_model

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optimize the deepfake model for real-time inference.")
    parser.add_argument("--model_path", default="models/saved/spatiotemporal_best.pth", help="Path to original model weights")
    parser.add_argument("--output_path", default="models/saved/spatiotemporal_quantized.pth", help="Path to save quantized weights")
    parser.add_argument("--backbone", default="efficientnet_b0", help="Model backbone used")
    
    args = parser.parse_args()
    
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    quantize_model(args.model_path, args.output_path, args.backbone)
