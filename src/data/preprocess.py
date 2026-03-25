import os
import cv2
import numpy as np
from PIL import Image
from facenet_pytorch import MTCNN
import torch
from tqdm import tqdm
import argparse

class VideoPreprocessor:
    def __init__(self, device='cpu', image_size=224, frames_per_video=30):
        """
        Initializes the VideoPreprocessor.
        
        Args:
            device (str): 'cuda' or 'cpu'
            image_size (int): Target size for cropped faces (e.g., 224 for ResNet)
            frames_per_video (int): Number of frames to extract per video
        """
        self.device = torch.device(device)
        self.image_size = image_size
        self.frames_per_video = frames_per_video
        
        # Initialize MTCNN for face detection
        # margin: Add some margin around the face
        self.mtcnn = MTCNN(
            image_size=image_size, margin=20, keep_all=False,
            device=self.device, post_process=False
        )

    def extract_and_process_image(self, image_path, output_dir, label):
        """
        Detects a face in a single image and saves it.
        
        Args:
            image_path (str): Path to the input image.
            output_dir (str): Directory where processed frames will be saved.
            label (str): 'real' or 'fake'
        """
        if not os.path.exists(image_path):
            print(f"Image not found: {image_path}")
            return False

        image_name = os.path.splitext(os.path.basename(image_path))[0]
        image_out_dir = os.path.join(output_dir, label, image_name)
        os.makedirs(image_out_dir, exist_ok=True)

        pil_img = Image.open(image_path).convert('RGB')
        
        face_tensor = self.mtcnn(pil_img)
        
        if face_tensor is not None:
            face_np = face_tensor.permute(1, 2, 0).cpu().numpy().astype(np.uint8)
            out_img = Image.fromarray(face_np)
        else:
            # Fallback to the whole image if no face is detected
            out_img = pil_img.resize((self.image_size, self.image_size))
            
        # Save it self.frames_per_video times to simulate a static video sequence
        for idx in range(self.frames_per_video):
            out_filename = os.path.join(image_out_dir, f"frame_{idx:04d}.jpg")
            out_img.save(out_filename)
        return True

    def extract_and_process_video(self, video_path, output_dir, label):
        """
        Extracts frames, detects faces, and saves them.
        
        Args:
            video_path (str): Path to the input video.
            output_dir (str): Directory where processed frames will be saved.
            label (str): 'real' or 'fake'
        """
        if not os.path.exists(video_path):
            print(f"Video not found: {video_path}")
            return False

        # Create output directory for this specific video
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        video_out_dir = os.path.join(output_dir, label, video_name)
        os.makedirs(video_out_dir, exist_ok=True)

        cap = cv2.VideoCapture(video_path)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if frame_count == 0:
            print(f"No frames in video: {video_path}")
            cap.release()
            return False

        # Determine frame indices to extract uniformly
        indices = np.linspace(0, frame_count - 1, self.frames_per_video, dtype=int)
        
        saved_count = 0
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                continue

            # OpenCv reads in BGR, convert to RGB for MTCNN
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)

            # Detect face and crop
            # MTCNN returns a cropped image tensor (if post_process=False, value range 0-255)
            # or None if no face is detected
            face_tensor = self.mtcnn(pil_img)
            
            if face_tensor is not None:
                # Convert back to PIL Image to save
                # Tensor is [C, H, W]
                # face_tensor should be uint8 because we set post_process=False
                face_np = face_tensor.permute(1, 2, 0).cpu().numpy().astype(np.uint8)
                face_pil = Image.fromarray(face_np)
                
                out_filename = os.path.join(video_out_dir, f"frame_{idx:04d}.jpg")
                face_pil.save(out_filename)
                saved_count += 1

        cap.release()
        # print(f"Saved {saved_count}/{self.frames_per_video} face frames for {video_name}")
        return saved_count > 0

def process_dataset(input_dir, output_dir, device='cpu'):
    """
    Assumes input_dir has subdirectories 'real' and 'fake' containing videos.
    """
    preprocessor = VideoPreprocessor(device=device)
    
    for label in ['real', 'fake']:
        label_dir = os.path.join(input_dir, label)
        if not os.path.exists(label_dir):
            print(f"Skipping {label_dir}, does not exist.")
            continue
            
        videos = [v for v in os.listdir(label_dir) if v.endswith(('.mp4', '.avi'))]
        print(f"Processing {len(videos)} videos in {label} directory...")
        
        for video in tqdm(videos):
            video_path = os.path.join(label_dir, video)
            preprocessor.extract_and_process_video(video_path, output_dir, label)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract faces from deepfake videos.")
    parser.add_argument("--input_dir", type=str, required=True, help="Path to raw dataset with 'real' and 'fake' subfolders")
    parser.add_argument("--output_dir", type=str, required=True, help="Path to save processed face frames")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    
    args = parser.parse_args()
    
    process_dataset(args.input_dir, args.output_dir, args.device)
    print("Preprocessing complete!")
