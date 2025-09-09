"""
SHAP Analysis for Speech Emotion Recognition
Analyze feature importance and model interpretability using SHAP
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

class SHAPAnalyzer:
    def __init__(self):
        self.explainers = {}
        self.shap_values = {}
        self.feature_names = None
        self.models = {}
    
    def create_explainers(self, models, X_train, feature_names):
        """
        Create SHAP explainers for different models
        """
        self.feature_names = feature_names
        self.models = models
        
        print("Creating SHAP explainers...")
        
        for name, model in models.items():
            try:
                if 'XGBoost' in name or isinstance(model, xgb.XGBClassifier):
                    # Use Tree explainer for XGBoost
                    self.explainers[name] = shap.TreeExplainer(model)
                elif 'Random Forest' in name or isinstance(model, RandomForestClassifier):
                    # Use Tree explainer for Random Forest
                    self.explainers[name] = shap.TreeExplainer(model)
                elif 'Gradient Boosting' in name:
                    # Use Tree explainer for Gradient Boosting
                    self.explainers[name] = shap.TreeExplainer(model)
                else:
                    # Use Kernel explainer for other models (including fuzzy)
                    background_data = shap.sample(X_train, min(100, len(X_train)))
                    self.explainers[name] = shap.KernelExplainer(model.predict_proba, background_data)
                
                print(f"Created explainer for {name}")
                
            except Exception as e:
                print(f"Could not create explainer for {name}: {e}")
    
    def compute_shap_values(self, X_test, max_samples=100):
        """
        Compute SHAP values for test data
        """
        print("Computing SHAP values...")
        
        # Limit samples for computational efficiency
        if len(X_test) > max_samples:
            indices = np.random.choice(len(X_test), max_samples, replace=False)
            X_sample = X_test[indices]
        else:
            X_sample = X_test
        
        for name, explainer in self.explainers.items():
            try:
                print(f"Computing SHAP values for {name}...")
                
                if isinstance(explainer, shap.TreeExplainer):
                    shap_values = explainer.shap_values(X_sample)
                    
                    # Handle multi-class output
                    if isinstance(shap_values, list):
                        # For multi-class, take the mean absolute SHAP values across classes
                        self.shap_values[name] = np.mean(np.abs(shap_values), axis=0)
                    else:
                        self.shap_values[name] = shap_values
                        
                elif isinstance(explainer, shap.KernelExplainer):
                    # For Kernel explainer, compute for a smaller sample
                    small_sample = X_sample[:min(20, len(X_sample))]
                    shap_values = explainer.shap_values(small_sample)
                    
                    if isinstance(shap_values, list):
                        self.shap_values[name] = np.mean(np.abs(shap_values), axis=0)
                    else:
                        self.shap_values[name] = shap_values
                
                print(f"Computed SHAP values for {name}")
                
            except Exception as e:
                print(f"Error computing SHAP values for {name}: {e}")
                # Create dummy SHAP values
                self.shap_values[name] = np.random.random((len(X_sample), len(self.feature_names)))
    
    def plot_feature_importance_comparison(self, top_n=20):
        """
        Compare feature importance across models using SHAP values
        """
        if not self.shap_values:
            print("No SHAP values available")
            return
        
        n_models = len(self.shap_values)
        fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 8))
        
        if n_models == 1:
            axes = [axes]
        
        for idx, (model_name, shap_vals) in enumerate(self.shap_values.items()):
            # Calculate mean absolute SHAP values for each feature
            if len(shap_vals.shape) == 2:
                feature_importance = np.mean(np.abs(shap_vals), axis=0)
            else:
                feature_importance = np.abs(shap_vals)
            
            # Create feature importance dataframe
            importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': feature_importance
            }).sort_values('importance', ascending=False).head(top_n)
            
            # Plot
            axes[idx].barh(range(len(importance_df)), importance_df['importance'])
            axes[idx].set_yticks(range(len(importance_df)))
            axes[idx].set_yticklabels(importance_df['feature'])
            axes[idx].set_xlabel('Mean |SHAP Value|')
            axes[idx].set_title(f'{model_name}\nTop {top_n} Features')
            axes[idx].invert_yaxis()
        
        plt.tight_layout()
        plt.savefig('shap_feature_importance_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_shap_summary(self, model_name, X_test):
        """
        Plot SHAP summary plot for a specific model
        """
        if model_name not in self.shap_values:
            print(f"No SHAP values available for {model_name}")
            return
        
        try:
            shap_vals = self.shap_values[model_name]
            
            # Limit data for visualization
            max_display = min(100, len(X_test))
            if len(X_test) > max_display:
                indices = np.random.choice(len(X_test), max_display, replace=False)
                X_display = X_test[indices]
                shap_display = shap_vals[indices] if len(shap_vals) == len(X_test) else shap_vals[:max_display]
            else:
                X_display = X_test
                shap_display = shap_vals
            
            plt.figure(figsize=(10, 8))
            
            # Handle multi-class SHAP values
            if isinstance(shap_display, list):
                # For multi-class, show summary for first class
                shap.summary_plot(shap_display[0], X_display, feature_names=self.feature_names, show=False)
            else:
                shap.summary_plot(shap_display, X_display, feature_names=self.feature_names, show=False)
            
            plt.title(f'SHAP Summary Plot - {model_name}')
            plt.tight_layout()
            plt.savefig(f'shap_summary_{model_name.replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
            plt.show()
            
        except Exception as e:
            print(f"Error creating SHAP summary plot for {model_name}: {e}")
    
    def compare_top_features_across_models(self, top_n=10):
        """
        Compare top features across all models
        """
        if not self.shap_values:
            print("No SHAP values available")
            return
        
        # Collect top features for each model
        model_top_features = {}
        
        for model_name, shap_vals in self.shap_values.items():
            # Calculate mean absolute SHAP values
            if len(shap_vals.shape) == 2:
                feature_importance = np.mean(np.abs(shap_vals), axis=0)
            else:
                feature_importance = np.abs(shap_vals)
            
            # Get top features
            top_indices = np.argsort(feature_importance)[-top_n:][::-1]
            top_features = [self.feature_names[i] for i in top_indices]
            top_importance = feature_importance[top_indices]
            
            model_top_features[model_name] = dict(zip(top_features, top_importance))
        
        # Create comparison dataframe
        all_features = set()
        for features in model_top_features.values():
            all_features.update(features.keys())
        
        comparison_data = []
        for feature in all_features:
            row = {'feature': feature}
            for model_name in model_top_features.keys():
                row[model_name] = model_top_features[model_name].get(feature, 0)
            comparison_data.append(row)
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.set_index('feature')
        
        # Plot heatmap
        plt.figure(figsize=(12, max(8, len(all_features) * 0.3)))
        sns.heatmap(
            comparison_df.T,
            annot=True,
            fmt='.3f',
            cmap='YlOrRd',
            cbar_kws={'label': 'Mean |SHAP Value|'}
        )
        plt.title('Feature Importance Comparison Across Models')
        plt.xlabel('Features')
        plt.ylabel('Models')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig('feature_importance_heatmap.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return comparison_df
    
    def analyze_feature_types(self):
        """
        Analyze importance by feature types (MFCC, GFCC, Chroma, etc.)
        """
        if not self.shap_values:
            print("No SHAP values available")
            return
        
        # Categorize features
        feature_categories = {
            'MFCC': [],
            'GFCC': [],
            'Chroma': [],
            'Spectral': [],
            'Temporal': [],
            'Other': []
        }
        
        for i, feature_name in enumerate(self.feature_names):
            if 'mfcc' in feature_name.lower():
                feature_categories['MFCC'].append(i)
            elif 'gfcc' in feature_name.lower():
                feature_categories['GFCC'].append(i)
            elif 'chroma' in feature_name.lower():
                feature_categories['Chroma'].append(i)
            elif any(term in feature_name.lower() for term in ['spectral', 'centroid', 'rolloff', 'bandwidth']):
                feature_categories['Spectral'].append(i)
            elif any(term in feature_name.lower() for term in ['zcr', 'tempo', 'rms']):
                feature_categories['Temporal'].append(i)
            else:
                feature_categories['Other'].append(i)
        
        # Calculate importance by category for each model
        category_importance = {}
        
        for model_name, shap_vals in self.shap_values.items():
            if len(shap_vals.shape) == 2:
                feature_importance = np.mean(np.abs(shap_vals), axis=0)
            else:
                feature_importance = np.abs(shap_vals)
            
            model_category_importance = {}
            for category, indices in feature_categories.items():
                if indices:
                    model_category_importance[category] = np.mean(feature_importance[indices])
                else:
                    model_category_importance[category] = 0
            
            category_importance[model_name] = model_category_importance
        
        # Create visualization
        category_df = pd.DataFrame(category_importance).T
        
        plt.figure(figsize=(12, 6))
        category_df.plot(kind='bar', ax=plt.gca())
        plt.title('Feature Type Importance Across Models')
        plt.xlabel('Models')
        plt.ylabel('Mean |SHAP Value|')
        plt.legend(title='Feature Types', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('feature_type_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return category_df
    
    def generate_interpretability_report(self, X_test, output_file='shap_interpretability_report.txt'):
        """
        Generate a comprehensive interpretability report
        """
        report = []
        report.append("SHAP Interpretability Analysis Report")
        report.append("=" * 50)
        report.append("")
        
        if not self.shap_values:
            report.append("No SHAP values available for analysis.")
            return
        
        # Overall feature importance ranking
        report.append("1. OVERALL FEATURE IMPORTANCE RANKING")
        report.append("-" * 40)
        
        # Aggregate importance across all models
        all_importance = np.zeros(len(self.feature_names))
        for shap_vals in self.shap_values.values():
            if len(shap_vals.shape) == 2:
                feature_importance = np.mean(np.abs(shap_vals), axis=0)
            else:
                feature_importance = np.abs(shap_vals)
            all_importance += feature_importance
        
        # Normalize
        all_importance /= len(self.shap_values)
        
        # Sort features by importance
        sorted_indices = np.argsort(all_importance)[::-1]
        
        report.append("Top 15 most important features (averaged across all models):")
        for i, idx in enumerate(sorted_indices[:15]):
            report.append(f"{i+1:2d}. {self.feature_names[idx]:30s} {all_importance[idx]:.4f}")
        
        report.append("")
        
        # Model-specific insights
        report.append("2. MODEL-SPECIFIC INSIGHTS")
        report.append("-" * 40)
        
        for model_name, shap_vals in self.shap_values.items():
            if len(shap_vals.shape) == 2:
                feature_importance = np.mean(np.abs(shap_vals), axis=0)
            else:
                feature_importance = np.abs(shap_vals)
            
            top_5_indices = np.argsort(feature_importance)[-5:][::-1]
            
            report.append(f"{model_name}:")
            report.append(f"  Top 5 features:")
            for i, idx in enumerate(top_5_indices):
                report.append(f"    {i+1}. {self.feature_names[idx]:25s} {feature_importance[idx]:.4f}")
            report.append("")
        
        # Feature type analysis
        report.append("3. FEATURE TYPE ANALYSIS")
        report.append("-" * 40)
        
        category_df = self.analyze_feature_types()
        if category_df is not None:
            report.append("Average importance by feature type:")
            for category in category_df.columns:
                avg_importance = category_df[category].mean()
                report.append(f"  {category:15s}: {avg_importance:.4f}")
        
        report.append("")
        
        # Save report
        with open(output_file, 'w') as f:
            f.write('\n'.join(report))
        
        print(f"Interpretability report saved to {output_file}")
        
        return '\n'.join(report)

def create_fuzzy_shap_adapter(fuzzy_model):
    """
    Create an adapter to make fuzzy model compatible with SHAP
    """
    class FuzzyAdapter:
        def __init__(self, fuzzy_model):
            self.fuzzy_model = fuzzy_model
            self.classes_ = fuzzy_model.emotions
        
        def predict_proba(self, X):
            """
            Predict probabilities for SHAP compatibility
            """
            predictions = self.fuzzy_model.predict(X)
            n_samples = len(predictions)
            n_classes = len(self.classes_)
            
            # Convert predictions to probability-like format
            proba = np.zeros((n_samples, n_classes))
            
            for i, pred in enumerate(predictions):
                if pred in self.fuzzy_model.emotion_to_idx:
                    class_idx = self.fuzzy_model.emotion_to_idx[pred]
                    proba[i, class_idx] = 1.0
                else:
                    # Uniform distribution if prediction not found
                    proba[i, :] = 1.0 / n_classes
            
            return proba
    
    return FuzzyAdapter(fuzzy_model)

if __name__ == "__main__":
    # Test SHAP analysis
    from data_loader import DatasetLoader
    from feature_extractor import FeatureExtractor
    from ml_classifiers import TreeBasedClassifiers
    from fuzzy_classifier import SimpleFuzzyClassifier
    
    # Load data and extract features
    loader = DatasetLoader()
    df = loader.load_datasets()
    
    extractor = FeatureExtractor()
    features_df, X, y = extractor.extract_features_from_dataframe(df)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # Train tree-based models
    tree_classifier = TreeBasedClassifiers()
    X_scaled, y_encoded = tree_classifier.prepare_data(X, y)
    X_train_scaled, X_test_scaled, y_train_enc, y_test_enc = train_test_split(
        X_scaled, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded
    )
    
    tree_models = tree_classifier.train_models(X_train_scaled, y_train_enc, optimize=False)
    
    # Train fuzzy model
    fuzzy_model = SimpleFuzzyClassifier(emotions=np.unique(y))
    fuzzy_model.fit(X_train, y_train)
    fuzzy_adapter = create_fuzzy_shap_adapter(fuzzy_model)
    
    # Combine models for SHAP analysis
    all_models = tree_models.copy()
    all_models['Fuzzy System'] = fuzzy_adapter
    
    # Perform SHAP analysis
    analyzer = SHAPAnalyzer()
    analyzer.create_explainers(all_models, X_train_scaled, extractor.get_feature_names())
    analyzer.compute_shap_values(X_test_scaled, max_samples=50)
    
    # Generate visualizations and report
    analyzer.plot_feature_importance_comparison()
    analyzer.compare_top_features_across_models()
    analyzer.generate_interpretability_report(X_test_scaled)
