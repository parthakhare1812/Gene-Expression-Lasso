from sklearn.linear_model import LassoCV, Lasso
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import pandas as pd

def train_lasso(X_train, y_train):
    """
    Trains a Lasso model using Cross-Validation to find the best alpha.
    """
    print("Training Lasso Model (this may take a moment)...")
    
    # LassoCV checks multiple alphas to find the best balance
    model = LassoCV(cv=5, random_state=42, n_jobs=-1, max_iter=10000)
    model.fit(X_train, y_train)
    
    print(f"✅ Best Alpha found: {model.alpha_:.4f}")
    return model

def evaluate_model(model, X_test, y_test):
    """
    Predicts and evaluates performance.
    """
    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    
    return mse, r2

def extract_biomarkers(model, feature_names):
    """
    Extracts genes with non-zero coefficients.
    """
    coefs = pd.Series(model.coef_, index=feature_names)
    
    # Filter out zero coefficients (genes Lasso dropped)
    biomarkers = coefs[coefs != 0].sort_values(key=abs, ascending=False)
    
    return biomarkers