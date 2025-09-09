"""
Tree-based Machine Learning Classifiers for Speech Emotion Recognition
Implements Random Forest, XGBoost, and Gradient Boosting classifiers
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import dump, load
import warnings
warnings.filterwarnings('ignore')

class TreeBasedClassifiers:
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.models = {}
        self.model_names = ['Random Forest', 'XGBoost', 'Gradient Boosting']
        self.is_fitted = False
    
    def prepare_data(self, X, y):
        """
        Prepare data for training
        """
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Scale features for gradient boosting (optional but can help)
        X_scaled = self.scaler.fit_transform(X)
        
        return X_scaled, y_encoded
    
    def create_models(self):
        """
        Create tree-based models with default parameters
        """
        self.models = {
            'Random Forest': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=self.random_state,
                n_jobs=-1
            ),
            'XGBoost': xgb.XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                eval_metric='mlogloss'
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                subsample=0.8,
                random_state=self.random_state
            )
        }
    
    def optimize_hyperparameters(self, X_train, y_train, cv=3):
        """
        Optimize hyperparameters using GridSearchCV
        """
        print("Optimizing hyperparameters...")
        
        # Parameter grids for each model
        param_grids = {
            'Random Forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, None],
                'min_samples_split': [2, 5, 10]
            },
            'XGBoost': {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 6, 9],
                'learning_rate': [0.01, 0.1, 0.2]
            },
            'Gradient Boosting': {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.1, 0.2]
            }
        }
        
        optimized_models = {}
        
        for name, model in self.models.items():
            print(f"Optimizing {name}...")
            
            grid_search = GridSearchCV(
                model,
                param_grids[name],
                cv=cv,
                scoring='accuracy',
                n_jobs=-1,
                verbose=0
            )
            
            grid_search.fit(X_train, y_train)
            optimized_models[name] = grid_search.best_estimator_
            
            print(f"Best parameters for {name}: {grid_search.best_params_}")
            print(f"Best CV score for {name}: {grid_search.best_score_:.4f}")
        
        self.models = optimized_models
        return optimized_models
    
    def train_models(self, X_train, y_train, optimize=True):
        """
        Train all tree-based models
        """
        print("Training tree-based classifiers...")
        
        # Create models
        self.create_models()
        
        # Optimize hyperparameters if requested
        if optimize:
            self.optimize_hyperparameters(X_train, y_train)
        
        # Train each model
        trained_models = {}
        for name, model in self.models.items():
            print(f"Training {name}...")
            model.fit(X_train, y_train)
            trained_models[name] = model
        
        self.models = trained_models
        self.is_fitted = True
        print("All models trained successfully!")
        
        return trained_models
    
    def evaluate_models(self, X_test, y_test):
        """
        Evaluate all models on test data
        """
        if not self.is_fitted:
            raise ValueError("Models must be trained before evaluation")
        
        results = {}
        predictions = {}
        
        print("Evaluating models...")
        print("="*50)
        
        for name, model in self.models.items():
            # Make predictions
            y_pred = model.predict(X_test)
            
            # Calculate accuracy
            accuracy = accuracy_score(y_test, y_pred)
            
            # Store results
            results[name] = {
                'accuracy': accuracy,
                'predictions': y_pred,
                'classification_report': classification_report(y_test, y_pred, output_dict=True)
            }
            predictions[name] = y_pred
            
            print(f"{name} Accuracy: {accuracy:.4f}")
            print(f"{name} Classification Report:")
            print(classification_report(y_test, y_pred))
            print("-"*50)
        
        return results, predictions
    
    def cross_validate_models(self, X, y, cv=5):
        """
        Perform cross-validation for all models
        """
        if not self.is_fitted:
            raise ValueError("Models must be trained before cross-validation")
        
        cv_results = {}
        
        print("Performing cross-validation...")
        print("="*50)
        
        for name, model in self.models.items():
            scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
            
            cv_results[name] = {
                'mean_accuracy': np.mean(scores),
                'std_accuracy': np.std(scores),
                'scores': scores
            }
            
            print(f"{name} CV Accuracy: {np.mean(scores):.4f} (+/- {np.std(scores) * 2:.4f})")
        
        print("="*50)
        return cv_results
    
    def get_feature_importance(self, feature_names):
        """
        Get feature importance from tree-based models
        """
        if not self.is_fitted:
            raise ValueError("Models must be trained before getting feature importance")
        
        importance_dict = {}
        
        for name, model in self.models.items():
            if hasattr(model, 'feature_importances_'):
                importance_dict[name] = dict(zip(feature_names, model.feature_importances_))
        
        return importance_dict
    
    def plot_feature_importance(self, feature_names, top_n=20):
        """
        Plot feature importance for all models
        """
        importance_dict = self.get_feature_importance(feature_names)
        
        if not importance_dict:
            print("No feature importance available")
            return
        
        fig, axes = plt.subplots(1, len(importance_dict), figsize=(15, 8))
        if len(importance_dict) == 1:
            axes = [axes]
        
        for idx, (model_name, importance) in enumerate(importance_dict.items()):
            # Sort features by importance
            sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)
            top_features = sorted_features[:top_n]
            
            features, scores = zip(*top_features)
            
            axes[idx].barh(range(len(features)), scores)
            axes[idx].set_yticks(range(len(features)))
            axes[idx].set_yticklabels(features)
            axes[idx].set_xlabel('Feature Importance')
            axes[idx].set_title(f'{model_name} - Top {top_n} Features')
            axes[idx].invert_yaxis()
        
        plt.tight_layout()
        plt.savefig('feature_importance_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_confusion_matrices(self, y_test, predictions):
        """
        Plot confusion matrices for all models
        """
        n_models = len(predictions)
        fig, axes = plt.subplots(1, n_models, figsize=(5*n_models, 4))
        
        if n_models == 1:
            axes = [axes]
        
        for idx, (model_name, y_pred) in enumerate(predictions.items()):
            cm = confusion_matrix(y_test, y_pred)
            
            sns.heatmap(
                cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=self.label_encoder.classes_,
                yticklabels=self.label_encoder.classes_,
                ax=axes[idx]
            )
            
            axes[idx].set_title(f'{model_name} Confusion Matrix')
            axes[idx].set_xlabel('Predicted')
            axes[idx].set_ylabel('Actual')
        
        plt.tight_layout()
        plt.savefig('confusion_matrices_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_models(self, filepath_prefix="model"):
        """
        Save trained models
        """
        if not self.is_fitted:
            raise ValueError("Models must be trained before saving")
        
        for name, model in self.models.items():
            filename = f"{filepath_prefix}_{name.replace(' ', '_').lower()}.joblib"
            dump(model, filename)
            print(f"Saved {name} to {filename}")
        
        # Save label encoder and scaler
        dump(self.label_encoder, f"{filepath_prefix}_label_encoder.joblib")
        dump(self.scaler, f"{filepath_prefix}_scaler.joblib")
    
    def load_models(self, filepath_prefix="model"):
        """
        Load trained models
        """
        for name in self.model_names:
            filename = f"{filepath_prefix}_{name.replace(' ', '_').lower()}.joblib"
            try:
                self.models[name] = load(filename)
                print(f"Loaded {name} from {filename}")
            except FileNotFoundError:
                print(f"Could not find {filename}")
        
        # Load label encoder and scaler
        try:
            self.label_encoder = load(f"{filepath_prefix}_label_encoder.joblib")
            self.scaler = load(f"{filepath_prefix}_scaler.joblib")
            self.is_fitted = True
        except FileNotFoundError:
            print("Could not find label encoder or scaler files")

def compare_model_performance(results):
    """
    Compare performance of different models
    """
    model_names = list(results.keys())
    accuracies = [results[name]['accuracy'] for name in model_names]
    
    # Create comparison plot
    plt.figure(figsize=(10, 6))
    bars = plt.bar(model_names, accuracies, color=['skyblue', 'lightcoral', 'lightgreen'])
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                f'{acc:.3f}', ha='center', va='bottom')
    
    plt.title('Model Performance Comparison')
    plt.xlabel('Models')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('model_performance_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print summary
    print("\nModel Performance Summary:")
    print("="*40)
    for name, acc in zip(model_names, accuracies):
        print(f"{name:20s}: {acc:.4f}")
    
    best_model = model_names[np.argmax(accuracies)]
    print(f"\nBest Model: {best_model} ({max(accuracies):.4f})")

if __name__ == "__main__":
    # Test tree-based classifiers
    from data_loader import DatasetLoader
    from feature_extractor import FeatureExtractor
    
    # Load data and extract features
    loader = DatasetLoader()
    df = loader.load_datasets()
    
    extractor = FeatureExtractor()
    features_df, X, y = extractor.extract_features_from_dataframe(df)
    
    # Initialize classifier
    classifier = TreeBasedClassifiers()
    
    # Prepare data
    X_scaled, y_encoded = classifier.prepare_data(X, y)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded
    )
    
    # Train models
    classifier.train_models(X_train, y_train, optimize=False)  # Skip optimization for quick test
    
    # Evaluate models
    results, predictions = classifier.evaluate_models(X_test, y_test)
    
    # Compare performance
    compare_model_performance(results)
    
    # Plot feature importance
    classifier.plot_feature_importance(extractor.get_feature_names())
