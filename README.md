# Speech Emotion Recognition (SER) with Fuzzy Inference Systems

This project implements a comprehensive Speech Emotion Recognition system that compares fuzzy inference systems with tree-based machine learning classifiers using the RAVDESS and EMODB datasets.

## Features

- **Multi-dataset Support**: RAVDESS and EMODB datasets with automatic download capabilities
- **Comprehensive Feature Extraction**: MFCC, GFCC, and Chroma features plus additional acoustic features
- **Fuzzy Inference System**: Custom fuzzy logic classifier for emotion recognition
- **Tree-based ML Classifiers**: Random Forest, XGBoost, and Gradient Boosting
- **SHAP Analysis**: Feature importance analysis and model interpretability
- **Visualization**: Comprehensive plots and analysis reports

## Project Structure

```
speech_emotion_recognition/
├── data_loader.py          # Dataset loading and preprocessing
├── feature_extractor.py    # Acoustic feature extraction
├── fuzzy_classifier.py     # Fuzzy inference system implementation
├── ml_classifiers.py       # Tree-based ML classifiers
├── shap_analysis.py        # SHAP interpretability analysis
├── main.py                 # Main execution script
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## Installation

1. Clone or download the project files
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Quick Start

Run the complete analysis pipeline:

```bash
python main.py
```

This will:
1. Load available datasets (or create sample data if datasets are not available)
2. Extract acoustic features (MFCC, GFCC, Chroma)
3. Train fuzzy inference system
4. Train tree-based ML classifiers (Random Forest, XGBoost, Gradient Boosting)
5. Compare model performance
6. Perform SHAP analysis for feature importance
7. Generate visualizations and reports

### Dataset Setup

#### RAVDESS Dataset
The RAVDESS dataset requires manual download due to licensing:
1. Visit: https://zenodo.org/record/1188976
2. Download and extract to `data/RAVDESS/`

#### EMODB Dataset
The EMODB dataset will be automatically downloaded, or you can download manually from:
http://emodb.bilderbar.info/download/

#### Sample Data
If no datasets are available, the system will automatically generate synthetic sample data for testing.

### Individual Components

You can also run individual components:

```python
# Load datasets
from data_loader import DatasetLoader
loader = DatasetLoader()
df = loader.load_datasets()

# Extract features
from feature_extractor import FeatureExtractor
extractor = FeatureExtractor()
features_df, X, y = extractor.extract_features_from_dataframe(df)

# Train fuzzy classifier
from fuzzy_classifier import SimpleFuzzyClassifier
fuzzy_model = SimpleFuzzyClassifier()
fuzzy_model.fit(X_train, y_train)

# Train tree-based classifiers
from ml_classifiers import TreeBasedClassifiers
tree_classifier = TreeBasedClassifiers()
tree_models = tree_classifier.train_models(X_train, y_train)

# SHAP analysis
from shap_analysis import SHAPAnalyzer
analyzer = SHAPAnalyzer()
analyzer.create_explainers(models, X_train, feature_names)
analyzer.compute_shap_values(X_test)
```

## Features Extracted

### MFCC (Mel-Frequency Cepstral Coefficients)
- 13 MFCC coefficients with mean, standard deviation, delta, and delta-delta
- Total: 52 MFCC features

### GFCC (Gammatone Frequency Cepstral Coefficients)
- 13 GFCC coefficients with mean, standard deviation, and delta
- Total: 39 GFCC features

### Chroma Features
- 12 chroma features with mean, standard deviation, and variance
- Total: 36 chroma features

### Additional Acoustic Features
- Zero Crossing Rate (mean, std)
- Spectral Centroid (mean, std)
- Spectral Rolloff (mean, std)
- Spectral Bandwidth (mean, std)
- RMS Energy (mean, std)
- Tempo
- Total: 11 additional features

**Total Features: 138**

## Models Implemented

### Fuzzy Inference System
- **SimpleFuzzyClassifier**: Centroid-based fuzzy classification using Gaussian membership functions
- **FuzzyEmotionClassifier**: Rule-based fuzzy system with linguistic variables (energy, pitch, tempo, spectral centroid)

### Tree-based ML Classifiers
- **Random Forest**: Ensemble of decision trees with bootstrap sampling
- **XGBoost**: Gradient boosting with advanced regularization
- **Gradient Boosting**: Sequential ensemble learning

## Emotions Supported

The system supports multiple emotion recognition depending on the dataset:

- **RAVDESS**: neutral, calm, happy, sad, angry, fearful, disgust, surprised
- **EMODB**: neutral, angry, boredom, disgust, fearful, happy, sad
- **Sample Data**: neutral, happy, sad, angry, fearful

## Output Files

The analysis generates several output files:

### Visualizations
- `feature_importance_comparison.png`: Feature importance across tree-based models
- `model_performance_comparison.png`: Accuracy comparison of all models
- `confusion_matrices_comparison.png`: Confusion matrices for all models
- `shap_feature_importance_comparison.png`: SHAP-based feature importance
- `feature_importance_heatmap.png`: Feature importance heatmap across models
- `feature_type_importance.png`: Importance by feature type (MFCC, GFCC, etc.)

### Reports
- `shap_interpretability_report.txt`: Comprehensive interpretability analysis

## Key Insights

1. **Feature Importance**: MFCC features typically dominate, but GFCC and Chroma provide complementary information
2. **Model Performance**: Tree-based models often outperform fuzzy systems in accuracy, but fuzzy systems provide better interpretability
3. **Feature Types**: Different feature types capture different aspects of emotional speech:
   - MFCC: Spectral envelope and formant structure
   - GFCC: Perceptually motivated representation
   - Chroma: Harmonic and tonal content

## Customization

### Adding New Features
Extend the `FeatureExtractor` class:

```python
def extract_custom_feature(self, audio_data, sr):
    # Your custom feature extraction
    return features

# Add to extract_all_features method
```

### Adding New Classifiers
Extend the classification framework:

```python
from sklearn.svm import SVC

# Add to TreeBasedClassifiers or create new class
self.models['SVM'] = SVC(probability=True)
```

### Custom Fuzzy Rules
Modify the fuzzy rule creation:

```python
# In FuzzyEmotionClassifier.create_fuzzy_rules()
rules.append(ctrl.Rule(
    self.energy['custom'] & self.pitch['custom'],
    self.emotion_output['custom_emotion']
))
```

## Performance Tips

1. **Dataset Size**: Larger datasets improve model performance
2. **Feature Selection**: Consider feature selection to reduce dimensionality
3. **Hyperparameter Tuning**: Enable optimization in TreeBasedClassifiers for better performance
4. **Cross-validation**: Use cross-validation for more robust evaluation
5. **Ensemble Methods**: Combine fuzzy and ML approaches for improved performance

## Troubleshooting

### Common Issues

1. **Dataset Not Found**: Ensure datasets are properly downloaded and extracted
2. **Memory Issues**: Reduce SHAP sample size or feature dimensions
3. **Slow Performance**: Disable hyperparameter optimization or reduce dataset size
4. **Import Errors**: Ensure all dependencies are installed correctly

### Performance Optimization

```python
# Reduce SHAP computation time
analyzer.compute_shap_values(X_test, max_samples=20)

# Skip hyperparameter optimization
tree_classifier.train_models(X_train, y_train, optimize=False)

# Use smaller feature set
extractor = FeatureExtractor(n_mfcc=8, n_gfcc=8, n_chroma=8)
```

## Citation

If you use this code in your research, please cite:

```bibtex
@software{speech_emotion_recognition,
  title={Speech Emotion Recognition with Fuzzy Inference Systems},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/speech-emotion-recognition}
}
```

## License

This project is licensed under the MIT License. See the LICENSE file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Acknowledgments

- RAVDESS dataset creators
- EMODB dataset creators
- scikit-learn, XGBoost, and SHAP communities
- librosa for audio processing capabilities
