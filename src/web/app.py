import os
import sys
import streamlit as st
import cv2
import torch
from PIL import Image
import numpy as np
import tempfile
import torch.nn.functional as F

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.models.spatio_temporal import SpatioTemporalModel
from src.data.preprocess import VideoPreprocessor
from src.data.dataset import get_transforms
from src.utils.grad_cam import GradCAM, overlay_heatmap

# Config
st.set_page_config(page_title="Deepfake Detector", layout="wide", page_icon="🕵️")

@st.cache_resource
def load_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SpatioTemporalModel(backbone='efficientnet_b0')
    # Use dummy weights if actual weights are not found (for demonstration)
    weights_path = 'models/saved/baseline_best.pth'  
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()
    return model, device

model, device = load_model()

# Setup Grad-CAM
# For SpatioTemporalModel with EfficientNet as backbone, target the last conv layer
target_layer = list(model.feature_extractor.children())[-1]
grad_cam = GradCAM(model, target_layer)

st.title("🕵️ Multimodal Deepfake Detection System")
st.markdown("Upload a video to analyze it using our Spatio-Temporal Model with Explainable AI (Grad-CAM).")

st.sidebar.header("Settings")
confidence_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.5)

uploaded_file = st.file_uploader("Upload Video or Image", type=['mp4', 'avi', 'mov', 'jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    is_video = uploaded_file.name.lower().endswith(('.mp4', '.avi', '.mov'))
    
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4' if is_video else '.jpg')
    tfile.write(uploaded_file.read())
    tfile.close()

    if is_video:
        st.video(tfile.name)
    else:
        st.image(tfile.name, caption="Uploaded Image")

    if st.button("🔍 Analyze Media"):
        with st.spinner("Extracting frames and detecting faces..."):
            preprocessor = VideoPreprocessor(device='cpu', image_size=224, frames_per_video=15)
            
            # Temporary directory for frames
            temp_dir = tempfile.mkdtemp()
            # Extract
            if is_video:
                success = preprocessor.extract_and_process_video(tfile.name, temp_dir, 'test')
            else:
                success = preprocessor.extract_and_process_image(tfile.name, temp_dir, 'test')
            
            if not success:
                st.error("Could not detect any faces in the video.")
            else:
                st.success("Face extraction complete. Running inference...")
                
                transform = get_transforms(is_train=False)
                video_name = os.path.splitext(os.path.basename(tfile.name))[0]
                frames_dir = os.path.join(temp_dir, 'test', video_name)
                
                frame_files = sorted([f for f in os.listdir(frames_dir) if f.endswith('.jpg')])
                
                # Inference Setup
                frames_tensor = []
                pil_frames = []
                for f_file in frame_files:
                    img_path = os.path.join(frames_dir, f_file)
                    img_pil = Image.open(img_path).convert('RGB')
                    pil_frames.append(np.array(img_pil))
                    frames_tensor.append(transform(img_pil))
                
                # Shape: (1, Seq_len, C, H, W)
                input_tensor = torch.stack(frames_tensor).unsqueeze(0).to(device)
                
                # Predict
                with torch.no_grad():
                    output = model(input_tensor)
                    prob = output.item()
                
                is_fake = prob > confidence_threshold
                
                # UI Result Showcase
                st.markdown("---")
                col1, col2 = st.columns(2)
                with col1:
                    if is_fake:
                        st.error(f"🚨 **FAKE MEDIA DETECTED** (Confidence: {prob*100:.2f}%)")
                    else:
                        st.success(f"✅ **REAL MEDIA** (Confidence: {(1-prob)*100:.2f}%)")
                
                st.markdown("### Explainable AI (Grad-CAM) Visualizations")
                st.markdown("Heatmaps show which spatial regions heavily influenced the model's decision.")
                
                # Generate Grad-CAM for the sequence
                mid_idx = len(frames_tensor) // 2
                mid_frame_orig = pil_frames[mid_idx]
                
                # Generate heatmaps acting as if CNN predicts Fake=1
                heatmaps = grad_cam.generate_heatmap(input_tensor, target_class_idx=1)
                heatmap = heatmaps[mid_idx]
                
                overlay = overlay_heatmap(mid_frame_orig, heatmap, alpha=0.5)
                
                st.image([mid_frame_orig, overlay], caption=["Original Frame", "Grad-CAM Heatmap"], width=300)

        # Cleanup temp file
        os.unlink(tfile.name)
