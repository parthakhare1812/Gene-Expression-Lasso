import pandas as pd
import numpy as np
from sklearn.datasets import make_regression

def load_data(use_synthetic=True, filepath=None):
    """
    Loads gene expression data.
    
    Args:
        use_synthetic (bool): If True, generates a p > n dataset.
        filepath (str): Path to CSV if use_synthetic is False.
        
    Returns:
        X (pd.DataFrame): Gene expression levels (Features)
        y (pd.Series): Clinical outcome (Target, e.g., Tumor Size)
    """
    if use_synthetic:
        print("🧪 Generating synthetic p > n dataset...")
        # n_samples=200, n_features=2000 (The classic p > n problem)
        # n_informative=20: Only 20 genes actually impact the result.
        X_np, y_np, coef = make_regression(
            n_samples=200, 
            n_features=2000, 
            n_informative=20, 
            noise=10.0, 
            coef=True, 
            random_state=42
        )
        
        # Create meaningful column names
        feature_names = [f"Gene_{i+1}" for i in range(X_np.shape[1])]
        X = pd.DataFrame(X_np, columns=feature_names)
        y = pd.Series(y_np, name="Tumor_Size_mm")
        
        print(f"✅ Data Loaded: {X.shape[0]} Patients, {X.shape[1]} Genes.")
        return X, y, coef
    
    else:
        # Load from CSV (Assumes last column is target)
        if filepath is None:
            raise ValueError("Filepath must be provided for real data.")
        df = pd.read_csv(filepath)
        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]
        return X, y, None