import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import argparse

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.data.dataset import DeepfakeVideoDataset, get_transforms
from src.models.baseline import BaselineCNN

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    # Use tqdm to show a progress bar during training
    pbar = tqdm(loader, desc="Training")
    for inputs, labels in pbar:
        # Move data to the selected computing device (GPU/CPU)
        inputs, labels = inputs.to(device), labels.to(device)
        
        # For baseline CNN, we flatten time and treat frames as independent samples.
        B, T, C, H, W = inputs.shape
        # Shape: (B * T, C, H, W)
        inputs = inputs.view(-1, C, H, W)
        
        # Expand labels to match flattened batch
        # From [B] to [B, T], then flatten to [B*T, 1]
        labels = labels.unsqueeze(1).repeat(1, T).view(-1, 1).float()
        
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        
        # Backward pass + optimize
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        
        # Calculate accuracy
        preds = (outputs > 0.5).float()
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        
        pbar.set_postfix({'loss': loss.item(), 'acc': correct/total})
        
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

def validate(model, loader, criterion, device):
    """
    Evaluates the model on the validation set.
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        pbar = tqdm(loader, desc="Validating")
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device), labels.to(device)
            B, T, C, H, W = inputs.shape
            inputs = inputs.view(-1, C, H, W)
            labels = labels.unsqueeze(1).repeat(1, T).view(-1, 1).float()
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * inputs.size(0)
            
            preds = (outputs > 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

def main(args):
    device = torch.device(args.device)
    
    # 1. Initialize dataset and dataloaders
    train_transforms = get_transforms(is_train=True)
    val_transforms = get_transforms(is_train=False)
    
    train_dir = os.path.join(args.data_dir, 'train')
    val_dir = os.path.join(args.data_dir, 'val')
    
    # Check if paths exist
    if not os.path.exists(train_dir) or not os.path.exists(val_dir):
        print(f"Error: {train_dir} or {val_dir} not found. Ensure preprocessed data exists.")
        return
        
    train_dataset = DeepfakeVideoDataset(train_dir, sequence_length=15, transform=train_transforms)
    val_dataset = DeepfakeVideoDataset(val_dir, sequence_length=15, transform=val_transforms)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    
    # 2. Initialize the baseline model
    model = BaselineCNN(backbone='efficientnet_b0', pretrained=True)
    model.to(device)
    
    # Binary Cross Entropy Loss for Binary Classification (Real/Fake)
    criterion = nn.BCELoss()
    # Adam optimizer is usually robust for these model architectures
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    
    best_val_loss = float('inf')
    
    print(f"Starting training for {args.epochs} epochs on {device}...")
    for epoch in range(args.epochs):
        print(f"\n--- Epoch {epoch+1}/{args.epochs} ---")
        
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
        
        # Save the best model weighing cross-validation metrics
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs('models/saved', exist_ok=True)
            torch.save(model.state_dict(), f'models/saved/baseline_best.pth')
            print("=> Best model saved!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Baseline CNN for Deepfake Detection")
    parser.add_argument("--data_dir", type=str, required=True, help="Directory containing train/val folders of preprocessed frames")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=8, help="Number of videos per batch")
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    
    args = parser.parse_args()
    main(args)
