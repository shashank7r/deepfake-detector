# Generalized Multimodal and Explainable Deepfake Detection System

## Overview
This project implements a generalized, multimodal deepfake detection system using Spatio-Temporal learning. It aims to accurately classify real and fake videos across multiple datasets by analyzing both spatial (frame-by-frame) and temporal (sequence) features, while incorporating explainable AI (XAI) techniques to highlight manipulated regions.

## Project Structure
- `datasets/`: Storage for downloaded datasets (FaceForensics++, Celeb-DF, DFDC).
- `notebooks/`: Jupyter notebooks for exploratory data analysis (EDA) and prototyping.
- `src/`: Source code directory.
  - `data/`: Data downloading, frame extraction, face detection, and preprocessing scripts.
  - `models/`: Neural network model definitions (CNN baselines, Spatio-Temporal LSTM/3D CNNs).
  - `training/`: Training and evaluation loops, data augmentation, domain adaptation.
  - `utils/`: Helper functions, Explainable AI (Grad-CAM) implementations.
  - `web/`: Web interface code (Streamlit) for real-time demonstration.

## Setup Instructions
1. Install dependencies: `pip install -r requirements.txt`
2. Prepare data using scripts in `src/data/`
3. Train models via `src/training/`
4. Run the web interface via `src/web/`
