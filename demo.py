"""
Demo script for Speech Emotion Recognition (SER) system
Uses sample synthetic data to demonstrate all features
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
from fuzzy_classifier import SimpleFuzzyClassifier
from ml_classifiers import TreeBasedClassifiers, compare_model_performance
from shap_analysis import SHAPAnalyzer, create_fuzzy_shap_adapter

def main():
    """
    Demo function to run the complete SER analysis pipeline with sample data
    """
    print("="*60)
    print("SPEECH EMOTION RECOGNITION (SER) DEMO")
    print("Using synthetic sample data for demonstration")
    print("="*60)
    print()
    
    # Step 1: Create sample data
    print("1. CREATING SAMPLE DATA")
    print("-" * 30)
    
    loader = DatasetLoader()
    # Force creation of sample data
    df = loader.create_sample_data()
    
    print(f"Total sample files created: {len(df)}")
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
    
    # Step 7: Feature Importance Analysis
    print("7. FEATURE IMPORTANCE ANALYSIS")
    print("-" * 30)
    
    # Get built-in feature importance from tree models
    importance_dict = tree_classifier.get_feature_importance(feature_names)
    if importance_dict:
        tree_classifier.plot_feature_importance(feature_names, top_n=15)
        print("Generated feature importance plots!")
    
    # Step 8: Simplified SHAP Analysis
    print("8. SIMPLIFIED INTERPRETABILITY ANALYSIS")
    print("-" * 30)
    
    try:
        # Create fuzzy adapter for SHAP
        fuzzy_adapter = create_fuzzy_shap_adapter(fuzzy_model)
        
        # Combine all models for SHAP analysis
        shap_models = {'Random Forest': tree_models['Random Forest']}  # Use only one model for demo
        shap_models['Fuzzy System'] = fuzzy_adapter
        
        # Initialize SHAP analyzer
        analyzer = SHAPAnalyzer()
        analyzer.create_explainers(shap_models, X_train_scaled[:10], feature_names)  # Use small sample
        
        # Compute SHAP values (very limited for demo)
        analyzer.compute_shap_values(X_test_scaled[:5], max_samples=5)
        
        # Generate basic analysis
        if analyzer.shap_values:
            analyzer.plot_feature_importance_comparison(top_n=10)
            print("Generated SHAP analysis!")
        
    except Exception as e:
        print(f"SHAP analysis skipped due to: {e}")
        print("This is normal for the demo version.")
    
    print()
    
    # Step 9: Additional Analysis
    print("9. ADDITIONAL ANALYSIS")
    print("-" * 30)
    
    # Plot confusion matrices
    print("Generating confusion matrices...")
    # Convert fuzzy predictions to encoded format for comparison
    fuzzy_pred_encoded = tree_classifier.label_encoder.transform(fuzzy_predictions)
    all_predictions = tree_predictions.copy()
    all_predictions['Fuzzy System'] = fuzzy_pred_encoded
    
    tree_classifier.plot_confusion_matrices(y_test_enc, all_predictions)
    
    print()
    
    # Step 10: Summary and Insights
    print("10. DEMO SUMMARY AND INSIGHTS")
    print("-" * 30)
    
    print("Demo Results:")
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
    
    print("\nDemo Features Demonstrated:")
    print("✓ Multi-emotion classification (5 emotions)")
    print("✓ Comprehensive feature extraction (MFCC, GFCC, Chroma)")
    print("✓ Fuzzy inference system implementation")
    print("✓ Tree-based ML classifiers (RF, XGBoost, GB)")
    print("✓ Model performance comparison")
    print("✓ Feature importance analysis")
    print("✓ Confusion matrix visualization")
    
    print("\nNext Steps for Real Data:")
    print("• Replace sample data with RAVDESS/EMODB datasets")
    print("• Enable hyperparameter optimization")
    print("• Expand SHAP analysis with larger samples")
    print("• Implement cross-validation")
    
    print()
    print("="*60)
    print("DEMO COMPLETE!")
    print("="*60)
    print("\nGenerated files:")
    print("• model_performance_comparison.png")
    print("• confusion_matrices_comparison.png")
    print("• feature_importance_comparison.png")
    print("• (Additional SHAP plots if analysis succeeded)")

if __name__ == "__main__":
    # Set up plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Run demo
    main()
