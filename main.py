"""
Main script for Speech Emotion Recognition (SER) using RAVDESS and EMODB datasets
Compares fuzzy inference systems with tree-based ML classifiers and analyzes feature importance using SHAP
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

# Import our modules
from data_loader import DatasetLoader
from feature_extractor import FeatureExtractor
from fuzzy_classifier import SimpleFuzzyClassifier, FuzzyEmotionClassifier
from ml_classifiers import TreeBasedClassifiers, compare_model_performance
from shap_analysis import SHAPAnalyzer, create_fuzzy_shap_adapter

def main():
    """
    Main function to run the complete SER analysis pipeline
    """
    print("="*60)
    print("SPEECH EMOTION RECOGNITION (SER) ANALYSIS")
    print("="*60)
    print()
    
    # Step 1: Load datasets
    print("1. LOADING DATASETS")
    print("-" * 30)
    
    loader = DatasetLoader()
    df = loader.load_datasets()
    
    print(f"Total audio files loaded: {len(df)}")
    print(f"Emotions in dataset: {df['emotion'].unique()}")
    print(f"Emotion distribution:")
    print(df['emotion'].value_counts())
    print()
    
    # Step 2: Extract features
    print("2. EXTRACTING ACOUSTIC FEATURES")
    print("-" * 30)
    
    extractor = FeatureExtractor()
    features_df, X, y = extractor.extract_features_from_dataframe(df)
    feature_names = extractor.get_feature_names()
    
    print(f"Feature matrix shape: {X.shape}")
    print(f"Number of features extracted: {len(feature_names)}")
    print("Feature types:")
    print(f"  - MFCC features: {len([f for f in feature_names if 'mfcc' in f])}")
    print(f"  - GFCC features: {len([f for f in feature_names if 'gfcc' in f])}")
    print(f"  - Chroma features: {len([f for f in feature_names if 'chroma' in f])}")
    print(f"  - Other features: {len([f for f in feature_names if not any(x in f for x in ['mfcc', 'gfcc', 'chroma'])])}")
    print()
    
    # Step 3: Split data
    print("3. SPLITTING DATA")
    print("-" * 30)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    print()
    
    # Step 4: Train Fuzzy Inference System
    print("4. TRAINING FUZZY INFERENCE SYSTEM")
    print("-" * 30)
    
    # Use SimpleFuzzyClassifier for more reliable results
    fuzzy_model = SimpleFuzzyClassifier(emotions=np.unique(y))
    fuzzy_model.fit(X_train, y_train, feature_names)
    
    # Evaluate fuzzy model
    fuzzy_accuracy, fuzzy_predictions = fuzzy_model.evaluate(X_test, y_test)
    print()
    
    # Step 5: Train Tree-based ML Classifiers
    print("5. TRAINING TREE-BASED ML CLASSIFIERS")
    print("-" * 30)
    
    tree_classifier = TreeBasedClassifiers()
    X_scaled, y_encoded = tree_classifier.prepare_data(X, y)
    
    # Split scaled data
    X_train_scaled, X_test_scaled, y_train_enc, y_test_enc = train_test_split(
        X_scaled, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded
    )
    
    # Train models (without optimization for faster execution)
    tree_models = tree_classifier.train_models(X_train_scaled, y_train_enc, optimize=False)
    
    # Evaluate tree-based models
    tree_results, tree_predictions = tree_classifier.evaluate_models(X_test_scaled, y_test_enc)
    print()
    
    # Step 6: Compare Model Performance
    print("6. COMPARING MODEL PERFORMANCE")
    print("-" * 30)
    
    # Combine results for comparison
    all_results = {
        'Fuzzy System': {'accuracy': fuzzy_accuracy}
    }
    all_results.update(tree_results)
    
    # Print comparison
    print("Model Performance Summary:")
    print("="*40)
    for model_name, result in all_results.items():
        accuracy = result['accuracy']
        print(f"{model_name:20s}: {accuracy:.4f}")
    
    # Find best model
    best_model = max(all_results.keys(), key=lambda x: all_results[x]['accuracy'])
    best_accuracy = all_results[best_model]['accuracy']
    print(f"\nBest Model: {best_model} ({best_accuracy:.4f})")
    
    # Create performance comparison plot
    compare_model_performance(all_results)
    print()
    
    # Step 7: SHAP Analysis
    print("7. SHAP FEATURE IMPORTANCE ANALYSIS")
    print("-" * 30)
    
    try:
        # Create fuzzy adapter for SHAP
        fuzzy_adapter = create_fuzzy_shap_adapter(fuzzy_model)
        
        # Combine all models for SHAP analysis
        shap_models = tree_models.copy()
        shap_models['Fuzzy System'] = fuzzy_adapter
        
        # Initialize SHAP analyzer
        analyzer = SHAPAnalyzer()
        analyzer.create_explainers(shap_models, X_train_scaled, feature_names)
        
        # Compute SHAP values (limit samples for efficiency)
        analyzer.compute_shap_values(X_test_scaled, max_samples=50)
        
        # Generate SHAP visualizations
        print("Generating SHAP visualizations...")
        analyzer.plot_feature_importance_comparison(top_n=15)
        
        # Compare top features across models
        comparison_df = analyzer.compare_top_features_across_models(top_n=10)
        
        # Analyze feature types
        category_df = analyzer.analyze_feature_types()
        
        # Generate interpretability report
        report = analyzer.generate_interpretability_report(X_test_scaled)
        print("SHAP analysis completed!")
        
    except Exception as e:
        print(f"SHAP analysis encountered an error: {e}")
        print("Continuing with basic feature importance analysis...")
        
        # Fallback: Use built-in feature importance from tree models
        importance_dict = tree_classifier.get_feature_importance(feature_names)
        if importance_dict:
            tree_classifier.plot_feature_importance(feature_names, top_n=15)
    
    print()
    
    # Step 8: Additional Analysis
    print("8. ADDITIONAL ANALYSIS")
    print("-" * 30)
    
    # Cross-validation results
    print("Performing cross-validation...")
    cv_results = tree_classifier.cross_validate_models(X_scaled, y_encoded, cv=3)
    
    # Plot confusion matrices
    print("Generating confusion matrices...")
    # Convert fuzzy predictions to encoded format for comparison
    fuzzy_pred_encoded = tree_classifier.label_encoder.transform(fuzzy_predictions)
    all_predictions = tree_predictions.copy()
    all_predictions['Fuzzy System'] = fuzzy_pred_encoded
    
    tree_classifier.plot_confusion_matrices(y_test_enc, all_predictions)
    
    print()
    
    # Step 9: Summary and Insights
    print("9. SUMMARY AND INSIGHTS")
    print("-" * 30)
    
    print("Key Findings:")
    print(f"• Best performing model: {best_model} with {best_accuracy:.1%} accuracy")
    
    # Analyze performance differences
    fuzzy_acc = all_results['Fuzzy System']['accuracy']
    tree_accuracies = [result['accuracy'] for name, result in all_results.items() if name != 'Fuzzy System']
    avg_tree_acc = np.mean(tree_accuracies)
    
    if fuzzy_acc > avg_tree_acc:
        print(f"• Fuzzy system outperformed tree-based models by {(fuzzy_acc - avg_tree_acc):.1%}")
    else:
        print(f"• Tree-based models outperformed fuzzy system by {(avg_tree_acc - fuzzy_acc):.1%}")
    
    print(f"• Feature extraction yielded {len(feature_names)} acoustic features")
    print("• MFCC, GFCC, and Chroma features provide complementary information")
    
    # Feature type insights
    mfcc_features = [f for f in feature_names if 'mfcc' in f]
    gfcc_features = [f for f in feature_names if 'gfcc' in f]
    chroma_features = [f for f in feature_names if 'chroma' in f]
    
    print(f"• MFCC features ({len(mfcc_features)}): Capture spectral envelope characteristics")
    print(f"• GFCC features ({len(gfcc_features)}): Provide perceptually motivated representation")
    print(f"• Chroma features ({len(chroma_features)}): Capture harmonic content")
    
    print("\nRecommendations:")
    if best_model == 'Fuzzy System':
        print("• Fuzzy inference systems show promise for emotion recognition")
        print("• Consider refining fuzzy rules based on domain expertise")
    else:
        print("• Tree-based models provide robust performance")
        print("• Consider ensemble methods combining fuzzy and tree-based approaches")
    
    print("• Feature selection could improve model efficiency")
    print("• Cross-dataset validation recommended for generalizability")
    
    print()
    print("="*60)
    print("ANALYSIS COMPLETE!")
    print("="*60)
    print("\nGenerated files:")
    print("• feature_importance_comparison.png")
    print("• model_performance_comparison.png")
    print("• confusion_matrices_comparison.png")
    print("• shap_feature_importance_comparison.png")
    print("• feature_importance_heatmap.png")
    print("• feature_type_importance.png")
    print("• shap_interpretability_report.txt")

if __name__ == "__main__":
    # Set up plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Run main analysis
    main()
