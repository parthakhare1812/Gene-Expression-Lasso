import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def plot_biomarkers(biomarkers):
    """
    Plots the top identified genes and their influence.
    """
    plt.figure(figsize=(10, 6))
    sns.barplot(x=biomarkers.values, y=biomarkers.index, palette="viridis")
    plt.title("Identified Biomarker Genes (Non-Zero Coefficients)")
    plt.xlabel("Coefficient Magnitude (Influence on Target)")
    plt.ylabel("Gene Name")
    plt.axvline(x=0, color='black', linestyle='--')
    plt.tight_layout()
    plt.show()

def plot_prediction_scatter(model, X_test, y_test):
    """
    Scatter plot of True vs Predicted values.
    """
    preds = model.predict(X_test)
    plt.figure(figsize=(8, 8))
    plt.scatter(y_test, preds, alpha=0.7, color='blue')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel("Actual Clinical Metric")
    plt.ylabel("Predicted Clinical Metric")
    plt.title("Lasso Regression: Actual vs Predicted")
    plt.show()