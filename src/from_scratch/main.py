
import numpy as np
from model import LinearRegression
from utils import load_and_prepare_data, split_and_scale, plot_results


def main():

  

    # Load data
    X, y, feature_names = load_and_prepare_data("data/train.csv")
    print(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features")

   
    X_train, X_val, y_train, y_val, scaler = split_and_scale(X, y)
    print(f"Train set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples")

    
    
    model = LinearRegression(learning_rate=0.01, iterations=1000)
    model.fit(X_train, y_train)

   
    train_rmse = model.rmse(X_train, y_train)
    val_rmse = model.rmse(X_val, y_val)

    train_r2 = model.score(X_train, y_train)
    val_r2 = model.score(X_val, y_val)

    print("\nModel Performance")
    print("-" * 40)
    print(f"Train RMSE      : ${train_rmse:,.2f}")
    print(f"Validation RMSE : ${val_rmse:,.2f}")
    print(f"Train R²        : {train_r2:.4f}")
    print(f"Validation R²   : {val_r2:.4f}")


    print("\nTop Influential Features")
    print("-" * 40)

    importance = np.abs(model.weights)
    top_indices = np.argsort(importance)[-5:][::-1]

    for idx in top_indices:
        print(f"{feature_names[idx]:20} {model.weights[idx]:.4f}")


    print("\nGenerating visualizations...")
    plot_results(model, X_train, y_train, X_val, y_val, save_path="results.png")

    print("\nFinished. Results saved to results.png\n")


if __name__ == "__main__":
    main()