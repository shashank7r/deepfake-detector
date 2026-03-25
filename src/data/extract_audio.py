import os
import subprocess
import librosa
import numpy as np
import torch
from librosa.feature import mfcc

class AudioProcessor:
    """
    Extracts and processes audio features (MFCCs) from videos to use in Multimodal Deepfake Detection.
    """
    def __init__(self, sample_rate=16000, n_mfcc=40, max_pad_len=200):
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.max_pad_len = max_pad_len

    def extract_audio_from_video(self, video_path, output_audio_path):
        """
        Uses ffmpeg to extract the audio track from the mp4 file as a wav file.
        Returns True if successful, False otherwise.
        """
        if not os.path.exists(video_path):
            return False
            
        # Ignore warning output
        command = [
            'ffmpeg', '-i', video_path, 
            '-vn', '-acodec', 'pcm_s16le', '-ar', str(self.sample_rate), '-ac', '1', 
            output_audio_path, '-y'
        ]
        
        try:
            # We use DEVNULL to avoid filling up the terminal
            subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            return True
        except subprocess.CalledProcessError:
            # Maybe the video has no audio track
            return False

    def load_and_process_audio(self, audio_path):
        """
        Loads a wav file and computes its Mel-frequency cepstral coefficients (MFCCs).
        Returns a torch Tensor.
        """
        try:
            # Load the audio file
            wave, sr = librosa.load(audio_path, sr=self.sample_rate, mono=True)
            
            # Extract MFCC features
            mfcc_features = mfcc(y=wave, sr=sr, n_mfcc=self.n_mfcc)
            
            # Pad or truncate to max_pad_len (Time steps)
            if mfcc_features.shape[1] > self.max_pad_len:
                mfcc_features = mfcc_features[:, :self.max_pad_len]
            else:
                pad_width = self.max_pad_len - mfcc_features.shape[1]
                mfcc_features = np.pad(mfcc_features, pad_width=((0, 0), (0, pad_width)), mode='constant')
                
            # Returns shape: (channels, time) expected by 1D CNN or directly as sequence
            return torch.tensor(mfcc_features, dtype=torch.float32)
            
        except Exception as e:
            # Fallback for empty or corrupt audio
            print(f"Failed to process {audio_path}: {e}")
            return torch.zeros((self.n_mfcc, self.max_pad_len), dtype=torch.float32)

if __name__ == "__main__":
    # Test stub
    processor = AudioProcessor()
    # Dummy tensor for zero padding test
    dummy = torch.zeros((40, 200)) # (N_MFCC, MaxLen)
    print(f"Audio Processor initialized. Output tensor shape expectation: {dummy.shape}")
