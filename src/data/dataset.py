import os
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

class DeepfakeVideoDataset(Dataset):
    """
    A Dataset class for the Spatio-Temporal Model (e.g., CNN + LSTM).
    It treats a sequence of face frames from one video as a single data instance.
    """
    def __init__(self, data_dir, sequence_length=15, transform=None):
        """
        Args:
            data_dir (str): Directory with processed frames. Ex: 'datasets/processed/train'
                            Should contain 'real' and 'fake' subfolders.
            sequence_length (int): Number of frames to sample per video.
            transform (callable, optional): PyTorch transforms to apply to frames.
        """
        self.data_dir = data_dir
        self.sequence_length = sequence_length
        self.transform = transform
        
        self.video_paths = []
        self.labels = []
        
        self._load_data()

    def _load_data(self):
        # 0 = Real, 1 = Fake
        label_mapping = {'real': 0, 'fake': 1}
        
        for label_name, label_val in label_mapping.items():
            label_dir = os.path.join(self.data_dir, label_name)
            if not os.path.exists(label_dir):
                continue
                
            # Each subdirectory here should be a video's folder containing '.jpg' frames
            for video_id in os.listdir(label_dir):
                vid_path = os.path.join(label_dir, video_id)
                if os.path.isdir(vid_path):
                    frames = sorted([f for f in os.listdir(vid_path) if f.endswith('.jpg')])
                    if len(frames) >= self.sequence_length:
                        self.video_paths.append(vid_path)
                        self.labels.append(label_val)

    def __len__(self):
        return len(self.video_paths)

    def __getitem__(self, idx):
        vid_path = self.video_paths[idx]
        label = self.labels[idx]
        
        frames = sorted([f for f in os.listdir(vid_path) if f.endswith('.jpg')])
        
        # Sample frames uniformly to meet sequence_length
        step = len(frames) / self.sequence_length
        sampled_indices = [int(i * step) for i in range(self.sequence_length)]
        
        video_tensor = []
        for f_idx in sampled_indices:
            frame_path = os.path.join(vid_path, frames[f_idx])
            img_pil = Image.open(frame_path).convert('RGB')
            
            if self.transform:
                img_tensor = self.transform(img_pil)
            else:
                # Default transform if none provided
                default_transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])
                img_tensor = default_transform(img_pil)
                
            video_tensor.append(img_tensor)
            
        # Stack into shape: (sequence_length, C, H, W)
        video_tensor = torch.stack(video_tensor)
        
        return video_tensor, torch.tensor(label, dtype=torch.float32)

def get_transforms(is_train=True):
    """
    Returns data augmentation transforms for training and validation.
    """
    if is_train:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
