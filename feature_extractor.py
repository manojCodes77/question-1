"""
Acoustic feature extraction for Speech Emotion Recognition
Extracts MFCC, GFCC, and Chroma features from audio files
"""
import numpy as np
import librosa
import pandas as pd
from scipy.fftpack import dct
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

class FeatureExtractor:
    def __init__(self, sr=22050, n_mfcc=13, n_gfcc=13, n_chroma=12):
        self.sr = sr
        self.n_mfcc = n_mfcc
        self.n_gfcc = n_gfcc
        self.n_chroma = n_chroma
    
    def extract_mfcc(self, audio_data, sr=None):
        """
        Extract MFCC features
        """
        if sr is None:
            sr = self.sr
            
        # Extract MFCC features
        mfccs = librosa.feature.mfcc(y=audio_data, sr=sr, n_mfcc=self.n_mfcc)
        
        # Calculate statistics
        mfcc_mean = np.mean(mfccs, axis=1)
        mfcc_std = np.std(mfccs, axis=1)
        mfcc_delta = librosa.feature.delta(mfccs)
        mfcc_delta_mean = np.mean(mfcc_delta, axis=1)
        mfcc_delta2 = librosa.feature.delta(mfccs, order=2)
        mfcc_delta2_mean = np.mean(mfcc_delta2, axis=1)
        
        # Combine all MFCC features
        mfcc_features = np.concatenate([
            mfcc_mean, mfcc_std, mfcc_delta_mean, mfcc_delta2_mean
        ])
        
        return mfcc_features
    
    def extract_gfcc(self, audio_data, sr=None):
        """
        Extract Gammatone Frequency Cepstral Coefficients (GFCC)
        Using a simplified implementation based on mel-scale
        """
        if sr is None:
            sr = self.sr
        
        # Get mel-scale spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio_data, sr=sr, n_mels=self.n_gfcc
        )
        
        # Apply logarithm
        log_mel_spec = librosa.power_to_db(mel_spec)
        
        # Apply DCT to get GFCC-like features
        gfccs = dct(log_mel_spec, type=2, axis=0, norm='ortho')[:self.n_gfcc]
        
        # Calculate statistics
        gfcc_mean = np.mean(gfccs, axis=1)
        gfcc_std = np.std(gfccs, axis=1)
        gfcc_delta = librosa.feature.delta(gfccs)
        gfcc_delta_mean = np.mean(gfcc_delta, axis=1)
        
        # Combine GFCC features
        gfcc_features = np.concatenate([
            gfcc_mean, gfcc_std, gfcc_delta_mean
        ])
        
        return gfcc_features
    
    def extract_chroma(self, audio_data, sr=None):
        """
        Extract Chroma features
        """
        if sr is None:
            sr = self.sr
            
        # Extract chroma features
        chroma = librosa.feature.chroma_stft(y=audio_data, sr=sr, n_chroma=self.n_chroma)
        
        # Calculate statistics
        chroma_mean = np.mean(chroma, axis=1)
        chroma_std = np.std(chroma, axis=1)
        chroma_var = np.var(chroma, axis=1)
        
        # Combine chroma features
        chroma_features = np.concatenate([
            chroma_mean, chroma_std, chroma_var
        ])
        
        return chroma_features
    
    def extract_additional_features(self, audio_data, sr=None):
        """
        Extract additional acoustic features
        """
        if sr is None:
            sr = self.sr
        
        features = []
        
        # Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(audio_data)
        features.extend([np.mean(zcr), np.std(zcr)])
        
        # Spectral centroid
        spectral_centroids = librosa.feature.spectral_centroid(y=audio_data, sr=sr)[0]
        features.extend([np.mean(spectral_centroids), np.std(spectral_centroids)])
        
        # Spectral rolloff
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio_data, sr=sr)[0]
        features.extend([np.mean(spectral_rolloff), np.std(spectral_rolloff)])
        
        # Spectral bandwidth
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio_data, sr=sr)[0]
        features.extend([np.mean(spectral_bandwidth), np.std(spectral_bandwidth)])
        
        # RMS energy
        rms = librosa.feature.rms(y=audio_data)[0]
        features.extend([np.mean(rms), np.std(rms)])
        
        # Tempo
        try:
            tempo, _ = librosa.beat.beat_track(y=audio_data, sr=sr)
            features.append(tempo)
        except:
            features.append(0)
        
        return np.array(features)
    
    def extract_all_features(self, audio_file_path):
        """
        Extract all features from an audio file
        """
        try:
            # Load audio file
            audio_data, sr = librosa.load(audio_file_path, sr=self.sr)
            
            # Check if audio data is valid
            if len(audio_data) == 0:
                print(f"Empty audio file: {audio_file_path}")
                return None
            
            # Ensure minimum length
            if len(audio_data) < sr * 0.1:  # At least 0.1 seconds
                # Pad with zeros if too short
                audio_data = np.pad(audio_data, (0, int(sr * 0.1) - len(audio_data)), 'constant')
            
            # Extract features with error handling
            try:
                mfcc_features = self.extract_mfcc(audio_data, sr)
            except Exception as e:
                print(f"MFCC extraction failed for {audio_file_path}: {e}")
                mfcc_features = np.zeros(self.n_mfcc * 4)  # Default values
            
            try:
                gfcc_features = self.extract_gfcc(audio_data, sr)
            except Exception as e:
                print(f"GFCC extraction failed for {audio_file_path}: {e}")
                gfcc_features = np.zeros(self.n_gfcc * 3)  # Default values
            
            try:
                chroma_features = self.extract_chroma(audio_data, sr)
            except Exception as e:
                print(f"Chroma extraction failed for {audio_file_path}: {e}")
                chroma_features = np.zeros(self.n_chroma * 3)  # Default values
            
            try:
                additional_features = self.extract_additional_features(audio_data, sr)
            except Exception as e:
                print(f"Additional features extraction failed for {audio_file_path}: {e}")
                additional_features = np.zeros(11)  # Default values
            
            # Ensure all features are 1D arrays
            mfcc_features = np.atleast_1d(mfcc_features)
            gfcc_features = np.atleast_1d(gfcc_features)
            chroma_features = np.atleast_1d(chroma_features)
            additional_features = np.atleast_1d(additional_features)
            
            # Combine all features
            all_features = np.concatenate([
                mfcc_features,
                gfcc_features,
                chroma_features,
                additional_features
            ])
            
            # Check for NaN or infinite values
            if not np.isfinite(all_features).all():
                print(f"Invalid feature values detected in {audio_file_path}")
                all_features = np.nan_to_num(all_features, nan=0.0, posinf=1.0, neginf=-1.0)
            
            return all_features
            
        except Exception as e:
            print(f"Error processing {audio_file_path}: {e}")
            return None
    
    def extract_features_from_dataframe(self, df):
        """
        Extract features from all files in a dataframe
        """
        features_list = []
        labels = []
        file_paths = []
        
        print("Extracting features from audio files...")
        for idx, row in tqdm(df.iterrows(), total=len(df)):
            features = self.extract_all_features(row['file_path'])
            
            if features is not None:
                features_list.append(features)
                labels.append(row['emotion'])
                file_paths.append(row['file_path'])
        
        if not features_list:
            raise ValueError("No features could be extracted from the audio files")
        
        # Convert to numpy arrays
        X = np.array(features_list)
        y = np.array(labels)
        
        # Create feature names
        feature_names = self.get_feature_names()
        
        # Create features dataframe
        features_df = pd.DataFrame(X, columns=feature_names)
        features_df['emotion'] = y
        features_df['file_path'] = file_paths
        
        print(f"Extracted {X.shape[1]} features from {X.shape[0]} audio files")
        
        return features_df, X, y
    
    def get_feature_names(self):
        """
        Generate feature names for all extracted features
        """
        feature_names = []
        
        # MFCC features
        for i in range(self.n_mfcc):
            feature_names.extend([
                f'mfcc_{i+1}_mean',
                f'mfcc_{i+1}_std',
                f'mfcc_{i+1}_delta_mean',
                f'mfcc_{i+1}_delta2_mean'
            ])
        
        # GFCC features
        for i in range(self.n_gfcc):
            feature_names.extend([
                f'gfcc_{i+1}_mean',
                f'gfcc_{i+1}_std',
                f'gfcc_{i+1}_delta_mean'
            ])
        
        # Chroma features
        for i in range(self.n_chroma):
            feature_names.extend([
                f'chroma_{i+1}_mean',
                f'chroma_{i+1}_std',
                f'chroma_{i+1}_var'
            ])
        
        # Additional features
        additional_names = [
            'zcr_mean', 'zcr_std',
            'spectral_centroid_mean', 'spectral_centroid_std',
            'spectral_rolloff_mean', 'spectral_rolloff_std',
            'spectral_bandwidth_mean', 'spectral_bandwidth_std',
            'rms_mean', 'rms_std',
            'tempo'
        ]
        feature_names.extend(additional_names)
        
        return feature_names

if __name__ == "__main__":
    # Test feature extraction
    from data_loader import DatasetLoader
    
    loader = DatasetLoader()
    df = loader.load_datasets()
    
    extractor = FeatureExtractor()
    features_df, X, y = extractor.extract_features_from_dataframe(df.head(5))  # Test with first 5 files
    
    print("Feature extraction completed!")
    print(f"Features shape: {X.shape}")
    print(f"Labels: {np.unique(y)}")
    print(features_df.head())
