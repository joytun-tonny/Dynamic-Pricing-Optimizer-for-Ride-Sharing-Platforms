import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, mean_absolute_percentage_error
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
import xgboost as xgb
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns
import joblib


class PricePredictor:
    """
    Main class for training and evaluating price prediction models
    """
    
    def __init__(self, random_state=42):
        """Initialize the price predictor"""
        self.random_state = random_state
        self.models = {}
        self.scaler = StandardScaler()
        self.best_model = None
        self.best_model_name = None
        self.feature_names = None
        
    def prepare_data(self, X, y, test_size=0.2, scale_features=False):
        """
        Split and optionally scale the data
        
        Parameters:
        -----------
        X : pandas.DataFrame
            Feature matrix
        y : pandas.Series
            Target variable
        test_size : float
            Proportion of data for testing
        scale_features : bool
            Whether to scale features
            
        Returns:
        --------
        tuple : (X_train, X_test, y_train, y_test)
        """
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state
        )
        
        self.feature_names = X.columns.tolist()
        
        # Scale if requested
        if scale_features:
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            X_train = pd.DataFrame(X_train_scaled, columns=X.columns, index=X_train.index)
            X_test = pd.DataFrame(X_test_scaled, columns=X.columns, index=X_test.index)
        
        print(f"Training set: {X_train.shape}")
        print(f"Test set: {X_test.shape}")
        
        return X_train, X_test, y_train, y_test
    
    def train_linear_regression(self, X_train, y_train, X_test, y_test):
        """Train Linear Regression model"""
        print("\n" + "="*80)
        print("Training Linear Regression...")
        print("="*80)
        
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        # Evaluate
        metrics = self._evaluate_model(y_train, y_pred_train, y_test, y_pred_test)
        
        self.models['Linear Regression'] = {
            'model': model,
            'metrics': metrics
        }
        
        return model, metrics
    
    def train_ridge_regression(self, X_train, y_train, X_test, y_test, alpha=1.0):
        """Train Ridge Regression model"""
        print("\n" + "="*80)
        print("Training Ridge Regression...")
        print("="*80)
        
        model = Ridge(alpha=alpha, random_state=self.random_state)
        model.fit(X_train, y_train)
        
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        metrics = self._evaluate_model(y_train, y_pred_train, y_test, y_pred_test)
        
        self.models['Ridge Regression'] = {
            'model': model,
            'metrics': metrics
        }
        
        return model, metrics
    
    def train_random_forest(self, X_train, y_train, X_test, y_test, 
                           n_estimators=200, max_depth=20):
        """Train Random Forest model"""
        print("\n" + "="*80)
        print("Training Random Forest...")
        print("="*80)
        
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=0
        )
        
        model.fit(X_train, y_train)
        
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        metrics = self._evaluate_model(y_train, y_pred_train, y_test, y_pred_test)
        
        self.models['Random Forest'] = {
            'model': model,
            'metrics': metrics
        }
        
        return model, metrics
    
    def train_gradient_boosting(self, X_train, y_train, X_test, y_test,
                               n_estimators=200, learning_rate=0.1):
        """Train Gradient Boosting model"""
        print("\n" + "="*80)
        print("Training Gradient Boosting...")
        print("="*80)
        
        model = GradientBoostingRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=5,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=self.random_state,
            verbose=0
        )
        
        model.fit(X_train, y_train)
        
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        metrics = self._evaluate_model(y_train, y_pred_train, y_test, y_pred_test)
        
        self.models['Gradient Boosting'] = {
            'model': model,
            'metrics': metrics
        }
        
        return model, metrics
    
    def train_xgboost(self, X_train, y_train, X_test, y_test,
                     n_estimators=200, learning_rate=0.1, max_depth=7):
        """Train XGBoost model"""
        print("\n" + "="*80)
        print("Training XGBoost...")
        print("="*80)
        
        model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            min_child_weight=3,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=0
        )
        
        model.fit(X_train, y_train)
        
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        metrics = self._evaluate_model(y_train, y_pred_train, y_test, y_pred_test)
        
        self.models['XGBoost'] = {
            'model': model,
            'metrics': metrics
        }
        
        return model, metrics
    
    def train_lightgbm(self, X_train, y_train, X_test, y_test,
                      n_estimators=200, learning_rate=0.1):
        """Train LightGBM model"""
        print("\n" + "="*80)
        print("Training LightGBM...")
        print("="*80)
        
        model = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=7,
            num_leaves=31,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=-1
        )
        
        model.fit(X_train, y_train)
        
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        metrics = self._evaluate_model(y_train, y_pred_train, y_test, y_pred_test)
        
        self.models['LightGBM'] = {
            'model': model,
            'metrics': metrics
        }
        
        return model, metrics
    
    def train_all_models(self, X_train, y_train, X_test, y_test):
        """Train all models and compare performance"""
        print("\n" + "="*80)
        print("TRAINING ALL MODELS")
        print("="*80)
        
        # Train each model
        self.train_linear_regression(X_train, y_train, X_test, y_test)
        self.train_ridge_regression(X_train, y_train, X_test, y_test)
        self.train_random_forest(X_train, y_train, X_test, y_test)
        self.train_gradient_boosting(X_train, y_train, X_test, y_test)
        self.train_xgboost(X_train, y_train, X_test, y_test)
        self.train_lightgbm(X_train, y_train, X_test, y_test)
        
        # Find best model
        self._select_best_model()
        
        return self.models
    
    def _evaluate_model(self, y_train, y_pred_train, y_test, y_pred_test):
        """Calculate evaluation metrics"""
        metrics = {
            'train_r2': r2_score(y_train, y_pred_train),
            'test_r2': r2_score(y_test, y_pred_test),
            'train_rmse': np.sqrt(mean_squared_error(y_train, y_pred_train)),
            'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred_test)),
            'train_mae': mean_absolute_error(y_train, y_pred_train),
            'test_mae': mean_absolute_error(y_test, y_pred_test)
        }
        
        # Print metrics
        print(f"  Train R²: {metrics['train_r2']:.4f}")
        print(f"  Test R²:  {metrics['test_r2']:.4f}")
        print(f"  Train RMSE: ${metrics['train_rmse']:.2f}")
        print(f"  Test RMSE:  ${metrics['test_rmse']:.2f}")
        print(f"  Train MAE: ${metrics['train_mae']:.2f}")
        print(f"  Test MAE:  ${metrics['test_mae']:.2f}")
        
        return metrics
    
    def _select_best_model(self):
        """Select the best model based on test R²"""
        best_r2 = -np.inf
        
        for name, info in self.models.items():
            test_r2 = info['metrics']['test_r2']
            if test_r2 > best_r2:
                best_r2 = test_r2
                self.best_model = info['model']
                self.best_model_name = name
        
        print("\n" + "="*80)
        print(f"🏆 BEST MODEL: {self.best_model_name}")
        print(f"   Test R²: {best_r2:.4f}")
        print("="*80)
    
    def compare_models(self):
        """
        Compare all trained models
        
        Returns:
        --------
        pandas.DataFrame
            Comparison table
        """
        comparison_data = []
        
        for name, info in self.models.items():
            metrics = info['metrics']
            comparison_data.append({
                'Model': name,
                'Train R²': metrics['train_r2'],
                'Test R²': metrics['test_r2'],
                'Train RMSE': metrics['train_rmse'],
                'Test RMSE': metrics['test_rmse'],
                'Train MAE': metrics['train_mae'],
                'Test MAE': metrics['test_mae']
            })
        
        df_comparison = pd.DataFrame(comparison_data)
        df_comparison = df_comparison.sort_values('Test R²', ascending=False)
        
        return df_comparison
    
    def plot_model_comparison(self, save_path=None):
        """Plot model comparison charts"""
        comparison_df = self.compare_models()
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # R² comparison
        axes[0].barh(comparison_df['Model'], comparison_df['Test R²'], color='skyblue')
        axes[0].set_xlabel('R² Score')
        axes[0].set_title('Model Comparison - R² Score', fontweight='bold')
        axes[0].set_xlim(0, 1)
        axes[0].grid(True, alpha=0.3)
        
        # RMSE comparison
        axes[1].barh(comparison_df['Model'], comparison_df['Test RMSE'], color='lightcoral')
        axes[1].set_xlabel('RMSE ($)')
        axes[1].set_title('Model Comparison - RMSE', fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        # MAE comparison
        axes[2].barh(comparison_df['Model'], comparison_df['Test MAE'], color='lightgreen')
        axes[2].set_xlabel('MAE ($)')
        axes[2].set_title('Model Comparison - MAE', fontweight='bold')
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
        
        return comparison_df
    
    def plot_predictions(self, X_test, y_test, model_name=None, save_path=None):
        """Plot actual vs predicted values"""
        if model_name is None:
            model_name = self.best_model_name
        
        model = self.models[model_name]['model']
        y_pred = model.predict(X_test)
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Scatter plot
        axes[0].scatter(y_test, y_pred, alpha=0.5, s=10)
        axes[0].plot([y_test.min(), y_test.max()], 
                    [y_test.min(), y_test.max()], 
                    'r--', linewidth=2, label='Perfect Prediction')
        axes[0].set_xlabel('Actual Price ($)')
        axes[0].set_ylabel('Predicted Price ($)')
        axes[0].set_title(f'{model_name}: Actual vs Predicted', fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Residual plot
        residuals = y_test - y_pred
        axes[1].scatter(y_pred, residuals, alpha=0.5, s=10)
        axes[1].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[1].set_xlabel('Predicted Price ($)')
        axes[1].set_ylabel('Residuals ($)')
        axes[1].set_title(f'{model_name}: Residual Plot', fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def get_feature_importance(self, model_name=None, top_n=15):
        """
        Get feature importance for tree-based models
        
        Parameters:
        -----------
        model_name : str, optional
            Name of model (uses best model if None)
        top_n : int
            Number of top features to return
            
        Returns:
        --------
        pandas.DataFrame
            Feature importance dataframe
        """
        if model_name is None:
            model_name = self.best_model_name
        
        model = self.models[model_name]['model']
        
        # Check if model has feature_importances_
        if not hasattr(model, 'feature_importances_'):
            print(f"⚠️ {model_name} does not support feature importance")
            return None
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return importance_df.head(top_n)
    
    def plot_feature_importance(self, model_name=None, top_n=15, save_path=None):
        """Plot feature importance"""
        importance_df = self.get_feature_importance(model_name, top_n)
        
        if importance_df is None:
            return
        
        plt.figure(figsize=(10, 6))
        sns.barplot(data=importance_df, x='importance', y='feature', palette='viridis')
        
        model_name = model_name or self.best_model_name
        plt.title(f'Feature Importance - {model_name}', fontsize=14, fontweight='bold')
        plt.xlabel('Importance Score')
        plt.ylabel('Feature')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
        
        return importance_df
    
    def hyperparameter_tuning(self, X_train, y_train, model_type='xgboost'):
        """
        Perform hyperparameter tuning using GridSearchCV
        
        Parameters:
        -----------
        X_train : pandas.DataFrame
            Training features
        y_train : pandas.Series
            Training target
        model_type : str
            Type of model ('xgboost', 'random_forest', 'lightgbm')
            
        Returns:
        --------
        best_model : trained model with best parameters
        best_params : dict of best parameters
        """
        print(f"\n{'='*80}")
        print(f"HYPERPARAMETER TUNING: {model_type.upper()}")
        print(f"{'='*80}")
        
        if model_type == 'xgboost':
            model = xgb.XGBRegressor(random_state=self.random_state, n_jobs=-1)
            param_grid = {
                'n_estimators': [100, 200, 300],
                'learning_rate': [0.05, 0.1, 0.15],
                'max_depth': [5, 7, 9],
                'subsample': [0.8, 0.9, 1.0]
            }
        elif model_type == 'random_forest':
            model = RandomForestRegressor(random_state=self.random_state, n_jobs=-1)
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 20, 30],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
        elif model_type == 'lightgbm':
            model = lgb.LGBMRegressor(random_state=self.random_state, n_jobs=-1, verbose=-1)
            param_grid = {
                'n_estimators': [100, 200, 300],
                'learning_rate': [0.05, 0.1, 0.15],
                'max_depth': [5, 7, 9],
                'num_leaves': [31, 50, 70]
            }
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Grid search
        grid_search = GridSearchCV(
            model, param_grid, cv=5,
            scoring='neg_mean_squared_error',
            n_jobs=-1, verbose=1
        )
        
        print("Starting grid search...")
        grid_search.fit(X_train, y_train)
        
        print(f"\n✅ Best parameters: {grid_search.best_params_}")
        print(f"✅ Best score: {-grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_, grid_search.best_params_
    
    def save_model(self, filepath, model_name=None):
        """Save model to file"""
        if model_name is None:
            model_name = self.best_model_name
        
        model = self.models[model_name]['model']
        joblib.dump(model, filepath)
        print(f"✅ Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load model from file"""
        model = joblib.load(filepath)
        print(f"✅ Model loaded from {filepath}")
        return model


# Example usage
if __name__ == "__main__":
    print("Machine Learning Models Module")
    print("Import this module to use model training functions")
    print("\nExample:")
    print("  from models import PricePredictor")
    print("  predictor = PricePredictor()")
    print("  X_train, X_test, y_train, y_test = predictor.prepare_data(X, y)")
    print("  predictor.train_all_models(X_train, y_train, X_test, y_test)")