import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc
import matplotlib.pyplot as plt
import argparse
import sys
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.data.dataset import DeepfakeVideoDataset, get_transforms
from src.models.spatio_temporal import SpatioTemporalModel
from src.models.baseline import BaselineCNN

def evaluate_model(model, loader, device):
    """
    Evaluates the model and computes comprehensive metrics suitable for the project report.
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        pbar = tqdm(loader, desc="Testing on Unseen Dataset")
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device), labels.to(device)
            
            # Predict
            outputs = model(inputs)
            
            # Since some models output shape [B, 1], flatten it
            probs = outputs.view(-1).cpu().numpy()
            predicted = (probs > 0.5).astype(int)
            targets = labels.view(-1).cpu().numpy()
            
            all_preds.extend(predicted)
            all_labels.extend(targets)
            all_probs.extend(probs)
            
    # Calculate Metrics
    acc = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    
    print("\n--- Test Results ---")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-Score : {f1:.4f}")
    
    return all_labels, all_probs

def plot_roc_curve(labels, probs, save_path="roc_curve.png"):
    """
    Calculates False Positive Rate, True Positive Rate, and AUC.
    Saves the plot to disk for the IEEE report/PPT.
    """
    fpr, tpr, _ = roc_curve(labels, probs)
    roc_auc = auc(fpr, tpr)
    
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.savefig(save_path)
    plt.close()
    print(f"ROC curve saved to {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate deepfake model metrics and ROC curve")
    parser.add_argument("--test_data_dir", required=True, help="Directory containing unseen test dataset")
    parser.add_argument("--model_path", required=True, help="Path to saved .pth model weights")
    parser.add_argument("--model_type", default="spatio_temporal", choices=['baseline', 'spatio_temporal'])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    
    args = parser.parse_args()
    
    device = torch.device(args.device)
    val_transforms = get_transforms(is_train=False)
    
    test_dataset = DeepfakeVideoDataset(args.test_data_dir, sequence_length=15, transform=val_transforms)
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)
    
    if args.model_type == 'baseline':
        model = BaselineCNN()
    else:
        model = SpatioTemporalModel()
        
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.to(device)
    
    labels, probs = evaluate_model(model, test_loader, device)
    plot_roc_curve(labels, probs, save_path="models/saved/roc_curve.png")
