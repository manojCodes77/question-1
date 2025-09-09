"""
Fuzzy Inference System for Speech Emotion Recognition
"""
import numpy as np
import pandas as pd
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

class FuzzyEmotionClassifier:
    def __init__(self, emotions=None):
        if emotions is None:
            self.emotions = ['neutral', 'happy', 'sad', 'angry', 'fearful']
        else:
            self.emotions = emotions
        
        self.n_emotions = len(self.emotions)
        self.emotion_to_idx = {emotion: idx for idx, emotion in enumerate(self.emotions)}
        self.idx_to_emotion = {idx: emotion for idx, emotion in enumerate(self.emotions)}
        
        self.scaler = MinMaxScaler()
        self.fuzzy_system = None
        self.is_trained = False
    
    def create_fuzzy_variables(self, feature_ranges):
        """
        Create fuzzy variables for key features
        """
        # Input variables - select most important features for fuzzy rules
        self.energy = ctrl.Antecedent(feature_ranges['energy'], 'energy')
        self.pitch = ctrl.Antecedent(feature_ranges['pitch'], 'pitch')
        self.tempo = ctrl.Antecedent(feature_ranges['tempo'], 'tempo')
        self.spectral_centroid = ctrl.Antecedent(feature_ranges['spectral_centroid'], 'spectral_centroid')
        
        # Output variable - emotion confidence
        self.emotion_output = ctrl.Consequent(np.arange(0, self.n_emotions, 1), 'emotion')
        
        # Define membership functions for inputs
        self.energy.automf(3, names=['low', 'medium', 'high'])
        self.pitch.automf(3, names=['low', 'medium', 'high'])
        self.tempo.automf(3, names=['slow', 'medium', 'fast'])
        self.spectral_centroid.automf(3, names=['low', 'medium', 'high'])
        
        # Define membership functions for emotions
        for i, emotion in enumerate(self.emotions):
            self.emotion_output[emotion] = fuzz.trimf(
                self.emotion_output.universe,
                [max(0, i-0.5), i, min(self.n_emotions-1, i+0.5)]
            )
    
    def create_fuzzy_rules(self):
        """
        Create fuzzy rules based on emotion characteristics
        """
        rules = []
        
        # Rules for different emotions based on acoustic characteristics
        
        # Happy: high energy, high pitch, fast tempo
        rules.append(ctrl.Rule(
            self.energy['high'] & self.pitch['high'] & self.tempo['fast'],
            self.emotion_output['happy']
        ))
        
        # Sad: low energy, low pitch, slow tempo
        rules.append(ctrl.Rule(
            self.energy['low'] & self.pitch['low'] & self.tempo['slow'],
            self.emotion_output['sad']
        ))
        
        # Angry: high energy, high pitch, fast tempo, high spectral centroid
        rules.append(ctrl.Rule(
            self.energy['high'] & self.pitch['high'] & self.spectral_centroid['high'],
            self.emotion_output['angry']
        ))
        
        # Fearful: medium energy, high pitch, medium tempo
        rules.append(ctrl.Rule(
            self.energy['medium'] & self.pitch['high'] & self.tempo['medium'],
            self.emotion_output['fearful']
        ))
        
        # Neutral: medium values for most features
        rules.append(ctrl.Rule(
            self.energy['medium'] & self.pitch['medium'] & self.tempo['medium'],
            self.emotion_output['neutral']
        ))
        
        # Additional rules for better coverage
        rules.append(ctrl.Rule(
            self.energy['low'] & self.spectral_centroid['low'],
            self.emotion_output['sad']
        ))
        
        rules.append(ctrl.Rule(
            self.energy['high'] & self.spectral_centroid['medium'],
            self.emotion_output['happy']
        ))
        
        # Handle cases not covered by specific rules
        if 'disgust' in self.emotions:
            rules.append(ctrl.Rule(
                self.energy['medium'] & self.pitch['medium'] & self.spectral_centroid['high'],
                self.emotion_output['disgust']
            ))
        
        if 'surprised' in self.emotions:
            rules.append(ctrl.Rule(
                self.energy['high'] & self.pitch['high'] & self.tempo['medium'],
                self.emotion_output['surprised']
            ))
        
        return rules
    
    def extract_key_features(self, X, feature_names):
        """
        Extract key features for fuzzy system
        """
        key_features = {}
        
        # Find indices of key features
        energy_idx = None
        pitch_idx = None
        tempo_idx = None
        spectral_centroid_idx = None
        
        for i, name in enumerate(feature_names):
            if 'rms_mean' in name:
                energy_idx = i
            elif 'mfcc_1_mean' in name:  # F0 approximation
                pitch_idx = i
            elif 'tempo' in name:
                tempo_idx = i
            elif 'spectral_centroid_mean' in name:
                spectral_centroid_idx = i
        
        # Extract features or use alternatives
        if energy_idx is not None:
            key_features['energy'] = X[:, energy_idx]
        else:
            # Use first MFCC as energy proxy
            key_features['energy'] = X[:, 0]
        
        if pitch_idx is not None:
            key_features['pitch'] = X[:, pitch_idx]
        else:
            # Use second MFCC as pitch proxy
            key_features['pitch'] = X[:, 1] if X.shape[1] > 1 else X[:, 0]
        
        if tempo_idx is not None:
            key_features['tempo'] = X[:, tempo_idx]
        else:
            # Use zero crossing rate as tempo proxy
            zcr_idx = next((i for i, name in enumerate(feature_names) if 'zcr_mean' in name), 0)
            key_features['tempo'] = X[:, zcr_idx]
        
        if spectral_centroid_idx is not None:
            key_features['spectral_centroid'] = X[:, spectral_centroid_idx]
        else:
            # Use third MFCC as spectral proxy
            key_features['spectral_centroid'] = X[:, 2] if X.shape[1] > 2 else X[:, 0]
        
        return key_features
    
    def fit(self, X, y, feature_names):
        """
        Train the fuzzy classifier
        """
        print("Training Fuzzy Emotion Classifier...")
        
        # Extract key features
        key_features = self.extract_key_features(X, feature_names)
        
        # Normalize features
        self.scaler.fit(X)
        X_scaled = self.scaler.transform(X)
        
        # Update key features with scaled values
        key_features_scaled = self.extract_key_features(X_scaled, feature_names)
        
        # Define feature ranges based on data
        feature_ranges = {}
        for feature_name, feature_data in key_features_scaled.items():
            feature_ranges[feature_name] = [
                np.min(feature_data) - 0.1,
                np.max(feature_data) + 0.1
            ]
        
        # Create fuzzy variables
        self.create_fuzzy_variables(feature_ranges)
        
        # Create fuzzy rules
        rules = self.create_fuzzy_rules()
        
        # Create fuzzy control system
        self.fuzzy_system = ctrl.ControlSystem(rules)
        self.fuzzy_simulation = ctrl.ControlSystemSimulation(self.fuzzy_system)
        
        self.is_trained = True
        print("Fuzzy system training completed!")
    
    def predict_single(self, sample):
        """
        Predict emotion for a single sample
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        # Extract key features
        key_features = {
            'energy': sample[0] if len(sample) > 0 else 0,
            'pitch': sample[1] if len(sample) > 1 else 0,
            'tempo': sample[-1] if len(sample) > 2 else 0,  # Assuming tempo is last feature
            'spectral_centroid': sample[2] if len(sample) > 2 else 0
        }
        
        try:
            # Set inputs
            self.fuzzy_simulation.input['energy'] = key_features['energy']
            self.fuzzy_simulation.input['pitch'] = key_features['pitch']
            self.fuzzy_simulation.input['tempo'] = key_features['tempo']
            self.fuzzy_simulation.input['spectral_centroid'] = key_features['spectral_centroid']
            
            # Compute result
            self.fuzzy_simulation.compute()
            
            # Get emotion output
            emotion_value = self.fuzzy_simulation.output['emotion']
            
            # Convert to emotion class
            emotion_idx = int(round(emotion_value))
            emotion_idx = max(0, min(emotion_idx, self.n_emotions - 1))
            
            return self.idx_to_emotion[emotion_idx]
            
        except Exception as e:
            # Fallback to most common emotion if fuzzy system fails
            return self.emotions[0]  # Return first emotion as default
    
    def predict(self, X):
        """
        Predict emotions for multiple samples
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        # Scale input data
        X_scaled = self.scaler.transform(X)
        
        predictions = []
        for i in range(len(X_scaled)):
            pred = self.predict_single(X_scaled[i])
            predictions.append(pred)
        
        return np.array(predictions)
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate the fuzzy classifier
        """
        predictions = self.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        
        print(f"Fuzzy Classifier Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, predictions))
        
        return accuracy, predictions

class SimpleFuzzyClassifier:
    """
    Simplified fuzzy classifier using centroid-based approach
    """
    def __init__(self, emotions=None):
        if emotions is None:
            self.emotions = ['neutral', 'happy', 'sad', 'angry', 'fearful']
        else:
            self.emotions = emotions
        
        self.emotion_to_idx = {emotion: idx for idx, emotion in enumerate(self.emotions)}
        self.centroids = {}
        self.scaler = MinMaxScaler()
        self.is_trained = False
    
    def fit(self, X, y, feature_names=None):
        """
        Train by computing emotion centroids
        """
        print("Training Simple Fuzzy Classifier...")
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Compute centroids for each emotion
        for emotion in self.emotions:
            emotion_mask = (y == emotion)
            if np.any(emotion_mask):
                self.centroids[emotion] = np.mean(X_scaled[emotion_mask], axis=0)
            else:
                # If emotion not in training data, use random centroid
                self.centroids[emotion] = np.random.random(X_scaled.shape[1])
        
        self.is_trained = True
        print("Simple fuzzy training completed!")
    
    def fuzzy_membership(self, sample, centroid, sigma=1.0):
        """
        Calculate fuzzy membership using Gaussian function
        """
        distance = np.linalg.norm(sample - centroid)
        return np.exp(-distance**2 / (2 * sigma**2))
    
    def predict(self, X):
        """
        Predict using fuzzy membership
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        X_scaled = self.scaler.transform(X)
        predictions = []
        
        for sample in X_scaled:
            memberships = {}
            
            # Calculate membership for each emotion
            for emotion, centroid in self.centroids.items():
                memberships[emotion] = self.fuzzy_membership(sample, centroid)
            
            # Choose emotion with highest membership
            best_emotion = max(memberships, key=memberships.get)
            predictions.append(best_emotion)
        
        return np.array(predictions)
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate the simple fuzzy classifier
        """
        predictions = self.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        
        print(f"Simple Fuzzy Classifier Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, predictions))
        
        return accuracy, predictions

if __name__ == "__main__":
    # Test fuzzy classifier
    from data_loader import DatasetLoader
    from feature_extractor import FeatureExtractor
    
    # Load data and extract features
    loader = DatasetLoader()
    df = loader.load_datasets()
    
    extractor = FeatureExtractor()
    features_df, X, y = extractor.extract_features_from_dataframe(df)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # Test simple fuzzy classifier
    simple_fuzzy = SimpleFuzzyClassifier(emotions=np.unique(y))
    simple_fuzzy.fit(X_train, y_train, extractor.get_feature_names())
    simple_fuzzy.evaluate(X_test, y_test)
