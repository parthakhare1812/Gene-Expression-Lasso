from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.model import train_lasso, evaluate_model, extract_biomarkers
from src.visualization import plot_biomarkers, plot_prediction_scatter

def main():
    # 1. Load Data (Simulating 2000 genes, 200 patients)
    X, y, true_coefs = load_data(use_synthetic=True)
    
    # 2. Preprocess (Standardization)
    X_train, X_test, y_train, y_test = preprocess_data(X, y)
    
    # 3. Train Model (LassoCV)
    model = train_lasso(X_train, y_train)
    
    # 4. Evaluate
    mse, r2 = evaluate_model(model, X_test, y_test)
    print(f"\n📊 Model Performance:")
    print(f"   MSE: {mse:.2f}")
    print(f"   R2 Score: {r2:.2f}")
    
    # 5. Feature Selection (The "Gene Discovery" phase)
    biomarkers = extract_biomarkers(model, X.columns)
    
    print(f"\n🧬 Biomarker Discovery:")
    print(f"   Original Genes: {X.shape[1]}")
    print(f"   Selected Genes: {len(biomarkers)}")
    print(f"   Top 5 Genes:\n{biomarkers.head(5)}")
    
    # 6. Visualize
    plot_biomarkers(biomarkers)
    plot_prediction_scatter(model, X_test, y_test)

if __name__ == "__main__":
    main()