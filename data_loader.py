"""
Data loading utilities for RAVDESS and EMODB datasets
"""
import os
import pandas as pd
import numpy as np
import librosa
import soundfile as sf
from tqdm import tqdm
from pathlib import Path
import requests
import zipfile
import shutil

class DatasetLoader:
    def __init__(self, data_dir="data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        # Emotion mappings
        self.ravdess_emotions = {
            1: 'neutral', 2: 'calm', 3: 'happy', 4: 'sad',
            5: 'angry', 6: 'fearful', 7: 'disgust', 8: 'surprised'
        }
        
        self.emodb_emotions = {
            'W': 'angry', 'L': 'boredom', 'E': 'disgust', 'A': 'fearful',
            'F': 'happy', 'T': 'sad', 'N': 'neutral'
        }
    
    def download_ravdess(self):
        """
        Download RAVDESS dataset
        Note: This is a placeholder - RAVDESS requires manual download due to licensing
        """
        ravdess_dir = self.data_dir / "RAVDESS"
        ravdess_dir.mkdir(exist_ok=True)
        
        print("RAVDESS dataset needs to be downloaded manually from:")
        print("https://zenodo.org/record/1188976")
        print(f"Please extract to: {ravdess_dir}")
        
        return ravdess_dir
    
    def download_emodb(self):
        """
        Download EMODB dataset
        """
        emodb_dir = self.data_dir / "EMODB"
        emodb_dir.mkdir(exist_ok=True)
        
        # EMODB is freely available
        url = "http://emodb.bilderbar.info/download/download.zip"
        zip_path = emodb_dir / "emodb.zip"
        
        if not (emodb_dir / "wav").exists():
            print("Downloading EMODB dataset...")
            try:
                response = requests.get(url, stream=True)
                with open(zip_path, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                
                # Extract
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    zip_ref.extractall(emodb_dir)
                
                # Clean up
                zip_path.unlink()
                print("EMODB dataset downloaded successfully!")
                
            except Exception as e:
                print(f"Error downloading EMODB: {e}")
                print("Please download manually from: http://emodb.bilderbar.info/download/")
        
        return emodb_dir
    
    def load_ravdess_metadata(self):
        """
        Load RAVDESS metadata and file paths
        """
        ravdess_dir = self.data_dir / "RAVDESS"
        audio_files = []
        
        # RAVDESS filename format: Modality-VocalChannel-Emotion-EmotionalIntensity-Statement-Repetition-Actor.wav
        for actor_dir in ravdess_dir.glob("Actor_*"):
            for audio_file in actor_dir.glob("*.wav"):
                filename_parts = audio_file.stem.split('-')
                if len(filename_parts) >= 7:
                    emotion_id = int(filename_parts[2])
                    intensity = int(filename_parts[3])
                    actor_id = int(filename_parts[6])
                    
                    audio_files.append({
                        'file_path': str(audio_file),
                        'emotion': self.ravdess_emotions.get(emotion_id, 'unknown'),
                        'emotion_id': emotion_id,
                        'intensity': intensity,
                        'actor_id': actor_id,
                        'dataset': 'RAVDESS'
                    })
        
        return pd.DataFrame(audio_files)
    
    def load_emodb_metadata(self):
        """
        Load EMODB metadata and file paths
        """
        emodb_dir = self.data_dir / "EMODB"
        audio_files = []
        
        # Find wav files in various possible locations
        wav_dirs = [emodb_dir / "wav", emodb_dir, emodb_dir / "EMODB" / "wav"]
        
        for wav_dir in wav_dirs:
            if wav_dir.exists():
                for audio_file in wav_dir.glob("*.wav"):
                    # EMODB filename format: [Speaker][Emotion][Text].wav
                    filename = audio_file.stem
                    if len(filename) >= 2:
                        speaker = filename[:2]
                        emotion_code = filename[2]
                        
                        audio_files.append({
                            'file_path': str(audio_file),
                            'emotion': self.emodb_emotions.get(emotion_code, 'unknown'),
                            'emotion_code': emotion_code,
                            'speaker': speaker,
                            'dataset': 'EMODB'
                        })
                break
        
        return pd.DataFrame(audio_files)
    
    def create_sample_data(self):
        """
        Create sample synthetic audio data for testing when datasets are not available
        """
        print("Creating sample synthetic data for testing...")
        sample_dir = self.data_dir / "sample"
        sample_dir.mkdir(exist_ok=True)
        
        sample_files = []
        emotions = ['neutral', 'happy', 'sad', 'angry', 'fearful']
        
        for i, emotion in enumerate(emotions):
            for j in range(5):  # 5 samples per emotion
                # Generate synthetic audio (1 second of noise)
                duration = 1.0
                sr = 22050
                samples = int(duration * sr)
                
                # Create different frequency patterns for different emotions
                t = np.linspace(0, duration, samples)
                if emotion == 'happy':
                    audio = 0.3 * np.sin(2 * np.pi * 440 * t) + 0.1 * np.random.randn(samples)
                elif emotion == 'sad':
                    audio = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.random.randn(samples)
                elif emotion == 'angry':
                    audio = 0.5 * np.sin(2 * np.pi * 880 * t) + 0.2 * np.random.randn(samples)
                elif emotion == 'fearful':
                    audio = 0.4 * np.sin(2 * np.pi * 660 * t) + 0.3 * np.random.randn(samples)
                else:  # neutral
                    audio = 0.2 * np.sin(2 * np.pi * 330 * t) + 0.05 * np.random.randn(samples)
                
                filename = f"sample_{emotion}_{j:02d}.wav"
                filepath = sample_dir / filename
                
                sf.write(filepath, audio, sr)
                
                sample_files.append({
                    'file_path': str(filepath),
                    'emotion': emotion,
                    'speaker': f'speaker_{j}',
                    'dataset': 'SAMPLE'
                })
        
        return pd.DataFrame(sample_files)
    
    def load_datasets(self):
        """
        Load all available datasets
        """
        datasets = []
        
        # Try to load RAVDESS
        try:
            ravdess_df = self.load_ravdess_metadata()
            if not ravdess_df.empty:
                datasets.append(ravdess_df)
                print(f"Loaded RAVDESS: {len(ravdess_df)} files")
        except Exception as e:
            print(f"Could not load RAVDESS: {e}")
        
        # Try to load EMODB
        try:
            self.download_emodb()
            emodb_df = self.load_emodb_metadata()
            if not emodb_df.empty:
                datasets.append(emodb_df)
                print(f"Loaded EMODB: {len(emodb_df)} files")
        except Exception as e:
            print(f"Could not load EMODB: {e}")
        
        # If no real datasets available, create sample data
        if not datasets:
            print("No real datasets available, creating sample data...")
            sample_df = self.create_sample_data()
            datasets.append(sample_df)
            print(f"Created sample data: {len(sample_df)} files")
        
        # Combine all datasets
        if datasets:
            combined_df = pd.concat(datasets, ignore_index=True)
            print(f"Total files loaded: {len(combined_df)}")
            return combined_df
        else:
            raise ValueError("No datasets could be loaded")

if __name__ == "__main__":
    loader = DatasetLoader()
    df = loader.load_datasets()
    print(df.head())
    print(f"Emotions available: {df['emotion'].unique()}")
