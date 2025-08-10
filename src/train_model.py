import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

def clean_numeric(value):
    """Convert various dash characters and strings to 0, then to float"""
    if pd.isna(value) or value in ['—', '-', '–', ' ', '']:
        return 0.0
    try:
        return float(value)
    except:
        return 0.0

def clean_targets(df):
    """Convert all target columns to numeric, handling dashes and other non-numeric values"""
    for col in df.columns:
        # Replace dash characters with 0
        df[col] = df[col].replace(['—', '-', '–', ' '], 0)
        
        # Convert to numeric, coercing errors to NaN
        df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Fill NaN values with 0
        df[col].fillna(0, inplace=True)
    return df

def plot_predictions(y_true, y_pred, target_names):
    """Visualize predictions vs actual values"""
    plt.figure(figsize=(15, 10))
    
    # Create subplots based on number of targets
    n_targets = len(target_names)
    n_rows = int(np.ceil(n_targets / 2))
    n_cols = min(2, n_targets)
    
    for i, col in enumerate(target_names):
        plt.subplot(n_rows, n_cols, i+1)
        
        # Convert to numpy arrays for plotting
        y_true_vals = y_true.iloc[:, i].values
        y_pred_vals = y_pred[:, i]
        
        # Skip if all values are zero
        if np.all(y_true_vals == 0):
            plt.text(0.5, 0.5, f"No data for {col}", 
                    ha='center', va='center', fontsize=12)
            continue
            
        plt.scatter(y_true_vals, y_pred_vals, alpha=0.6)
        
        # Create reference line
        min_val = min(np.min(y_true_vals), np.min(y_pred_vals))
        max_val = max(np.max(y_true_vals), np.max(y_pred_vals))
        plt.plot([min_val, max_val], [min_val, max_val], 'r--')
        
        plt.xlabel(f"Actual {col}")
        plt.ylabel(f"Predicted {col}")
        plt.title(col)
        plt.grid(True)
    
    plt.tight_layout()
    
    # Save plot
    reports_dir = os.path.join(os.path.dirname(__file__), "..", "reports")
    if not os.path.exists(reports_dir):
        os.makedirs(reports_dir)
        
    plot_path = os.path.join(reports_dir, "predictions_vs_actual.png")
    plt.savefig(plot_path)
    print(f"Predictions vs actual plot saved to: {plot_path}")
    plt.close()

def plot_feature_importance(model, feature_names, target_names):
    """Visualize feature importance for each target"""
    n_targets = len(target_names)
    plt.figure(figsize=(15, 5 * n_targets))
    
    for i, col in enumerate(target_names):
        # Get feature importances for this target
        if hasattr(model.estimators_[i], 'feature_importances_'):
            importances = model.estimators_[i].feature_importances_
            
            # Sort features by importance
            indices = np.argsort(importances)[::-1]
            sorted_features = [feature_names[j] for j in indices]
            
            # Create subplot
            plt.subplot(n_targets, 1, i+1)
            plt.title(f"Feature Importance for {col}")
            plt.bar(range(len(importances)), importances[indices], align="center")
            plt.xticks(range(len(importances)), sorted_features, rotation=45, ha="right")
    
    plt.tight_layout()
    
    # Save plot
    reports_dir = os.path.join(os.path.dirname(__file__), "..", "reports")
    plot_path = os.path.join(reports_dir, "feature_importance.png")
    plt.savefig(plot_path)
    print(f"Feature importance plot saved to: {plot_path}")
    plt.close()

def main():
    # Path setup
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.normpath(os.path.join(script_dir, "..", "dataset", "training_data.csv"))
    model_path = os.path.normpath(os.path.join(script_dir, "..", "models", "component_predictor.pkl"))
    
    # Create models directory if not exists
    models_dir = os.path.dirname(model_path)
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
    
    # Load training data
    print(f"Loading training data from: {data_path}")
    try:
        data = pd.read_csv(data_path)
    except Exception as e:
        print(f"❌ Error loading training data: {str(e)}")
        return
        
    # Check if data is loaded correctly
    if data.empty:
        print("❌ Error: Training data is empty!")
        return
        
    print(f"\nData shape: {data.shape}")
    print("\nFirst 5 rows:")
    print(data.head())
    
    # Identify feature and target columns
    feature_columns = [col for col in data.columns if col.startswith(('measured_', 'width_to_', 'category_', 'type_'))]
    target_columns = [col for col in data.columns if col.startswith('spec_')]
    
    # Handle case where no features/targets are found
    if not feature_columns:
        print("\n❌ Error: No feature columns found!")
        print("Columns in data:", data.columns.tolist())
        return
        
    if not target_columns:
        print("\n❌ Error: No target columns found!")
        print("Columns in data:", data.columns.tolist())
        return
        
    print("\nFeature columns:", feature_columns)
    print("Target columns:", target_columns)
    
    X = data[feature_columns]
    y = data[target_columns]
    
    # Clean target values
    y = clean_targets(y)
    
    # Split data - use 100% for training if small dataset
    test_size = 0.2 if len(data) > 10 else 0.0
    if test_size > 0:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        print(f"\nTraining samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")
    else:
        print("\nSmall dataset - using all data for training")
        X_train, y_train = X, y
        X_test, y_test = None, None
    
    # Feature scaling
    print("\nApplying feature scaling...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    if X_test is not None:
        X_test_scaled = scaler.transform(X_test)
    else:
        X_test_scaled = None
    
    # Create and train model
    print("\nTraining model...")
    try:
        # Adjust model complexity based on dataset size
        n_estimators = 100 if len(X_train) > 50 else 50
        max_depth = 10 if len(X_train) > 50 else 5
        
        base_model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=3,
            random_state=42,
            n_jobs=-1  # Use all CPU cores
        )
        
        model = MultiOutputRegressor(base_model)
        model.fit(X_train_scaled, y_train)
        print("✅ Model training complete")
    except Exception as e:
        print(f"❌ Model training failed: {str(e)}")
        return
    
    # Evaluate model if test data exists
    if X_test_scaled is not None and y_test is not None:
        print("\nEvaluating model performance...")
        y_pred = model.predict(X_test_scaled)
        
        # Calculate metrics per target
        mae = mean_absolute_error(y_test, y_pred, multioutput='raw_values')
        r2 = r2_score(y_test, y_pred, multioutput='raw_values')
        
        print("\nPerformance per specification:")
        for i, col in enumerate(target_columns):
            print(f"{col}:")
            print(f"  MAE = {mae[i]:.4f} mm")
            print(f"  R² = {r2[i]:.4f}")
        
        # Overall metrics
        overall_mae = mean_absolute_error(y_test, y_pred)
        overall_r2 = r2_score(y_test, y_pred)
        print(f"\nOverall MAE: {overall_mae:.4f} mm")
        print(f"Overall R²: {overall_r2:.4f}")
        
        # Create visualizations
        plot_predictions(y_test, y_pred, target_columns)
        
    else:
        print("\nSkipping evaluation - no test data available")
    
    # Plot feature importance
    try:
        plot_feature_importance(model, feature_columns, target_columns)
    except Exception as e:
        print(f"⚠️ Could not create feature importance plot: {str(e)}")
    
    # Save model and scaler
    model_data = {
        'model': model,
        'scaler': scaler,
        'feature_columns': feature_columns,
        'target_columns': target_columns
    }
    
    try:
        joblib.dump(model_data, model_path)
        print(f"\n✅ Model saved to: {model_path}")
    except Exception as e:
        print(f"❌ Failed to save model: {str(e)}")

if __name__ == "__main__":
    main()