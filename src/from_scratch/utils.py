
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def load_and_prepare_data(filepath):
    """Load data and prepare features"""

    df = pd.read_csv(filepath)
    
    
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    num_cols.remove('SalePrice')

    X = df[num_cols].copy()
    y = df['SalePrice'].copy()

    X = X.fillna(X.mean())
    
    return X, y, num_cols

def split_and_scale(X, y, test_size=0.2):
    """Split data and scale features"""

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    return X_train_scaled, X_val_scaled, y_train, y_val, scaler

def plot_results(model, X_train, y_train, X_val, y_val, save_path=None):
    """Simple plots to check model performance"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    
    axes[0].plot(model.losses)
    axes[0].set_title('Learning Curve')
    axes[0].set_xlabel('Iteration')
    axes[0].set_ylabel('Loss')
    
  
    y_pred_val = model.predict(X_val)
    axes[1].scatter(y_val, y_pred_val, alpha=0.5)
    axes[1].plot([y_val.min(), y_val.max()], [y_val.min(), y_val.max()], 'r--')
    axes[1].set_xlabel('Actual Price')
    axes[1].set_ylabel('Predicted Price')
    axes[1].set_title(f'Predictions (R² = {model.score(X_val, y_val):.3f})')
    
    residuals = y_val - y_pred_val
    axes[2].scatter(y_pred_val, residuals, alpha=0.5)
    axes[2].axhline(y=0, color='r', linestyle='--')
    axes[2].set_xlabel('Predicted Price')
    axes[2].set_ylabel('Residuals')
    axes[2].set_title('Residual Plot')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    plt.show()