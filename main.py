import pandas as pd
import numpy as np
import torch
import joblib
import pickle
import os
from sklearn.model_selection import train_test_split
import sys

# Ensure local imports work
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from preprocessing.clean_data import load_and_clean_data, get_feature_names
from optimization.genetic_algo import FeatureSelectionGA
from fuzzy_system.anfis_model import ANFIS, train_anfis
from ml_baseline.random_forest import BaselineRF

def train_system():
    print("1. Loading and cleaning data...")
    # Determine absolute path
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, "data", "diabetes.csv")
    
    X, y, scaler = load_and_clean_data(data_path)
    if X is None:
        print("Failed to load dataset.")
        return
        
    print(f"Dataset shape: {X.shape}")
    
    # 2. GA Feature Selection
    print("\n2. Running GA for Feature Selection...")
    # Lower pop size for speed since we are running interactively
    ga = FeatureSelectionGA(X, y, pop_size=10, num_generations=5)
    best_features_mask = ga.run()
    
    # Assume we force at least 3 features or use top indices
    selected_indices = np.where(best_features_mask == 1)[0]
    
    # Guard against too many features to avoid 3^N blowing up
    if len(selected_indices) > 5:
        print("Trimming features to top 4 for ANFIS performance...")
        # Use RF feature importances to trim
        from sklearn.ensemble import RandomForestClassifier
        temp_rf = RandomForestClassifier(random_state=42).fit(X.iloc[:, selected_indices], y)
        importances = temp_rf.feature_importances_
        top_4 = np.argsort(importances)[::-1][:4]
        selected_indices = selected_indices[top_4]
        
    X_selected = X.iloc[:, selected_indices]
    feature_names = get_feature_names()
    selected_feature_names = [feature_names[i] for i in selected_indices]
    
    print(f"Selected Features ({len(selected_indices)}):", selected_feature_names)
    
    # Prepare split
    X_train, X_test, y_train, y_test = train_test_split(X_selected, y, test_size=0.2, random_state=42)
    
    # 3. Baseline Random Forest
    print("\n3. Training Baseline Random Forest...")
    rf = BaselineRF()
    rf.train(X_train, y_train)
    rf_results = rf.evaluate(X_test, y_test)
    print("RF Results:", rf_results)
    
    # 4. ANFIS
    print("\n4. Training ANFIS...")
    # Initialize ANFIS with limited MFs to avoid rule explosion
    num_mfs = 3 if len(selected_indices) <= 4 else 2
    anfis_model = ANFIS(num_features=len(selected_indices), num_mfs=num_mfs)
    
    trained_anfis = train_anfis(anfis_model, X_train.values, y_train.values, epochs=150, lr=0.01)
    
    # Evaluate ANFIS
    trained_anfis.eval()
    with torch.no_grad():
        X_test_tensor = torch.FloatTensor(X_test.values)
        y_pred_prob = trained_anfis(X_test_tensor).numpy().flatten()
        y_pred = (y_pred_prob > 0.5).astype(int)
        
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        anfis_acc = accuracy_score(y_test, y_pred)
        anfis_prec = precision_score(y_test, y_pred, zero_division=0)
        anfis_rec = recall_score(y_test, y_pred, zero_division=0)
        anfis_f1 = f1_score(y_test, y_pred, zero_division=0)
        
        print("ANFIS Results:")
        print({"Accuracy": anfis_acc, "Precision": anfis_prec, "Recall": anfis_rec, "F1": anfis_f1})
        
    print("\n5. Saving Models & Meta...")
    meta = {
        "selected_indices": selected_indices,
        "selected_feature_names": selected_feature_names,
        "num_mfs": num_mfs,
        "rf_results": rf_results,
        "anfis_results": {"Accuracy": anfis_acc, "Precision": anfis_prec, "Recall": anfis_rec, "F1": anfis_f1}
    }
    
    torch.save(trained_anfis.state_dict(), os.path.join(base_dir, "anfis_weights.pth"))
    joblib.dump(scaler, os.path.join(base_dir, "scaler.pkl"))
    with open(os.path.join(base_dir, "model_meta.pkl"), "wb") as f:
        pickle.dump(meta, f)
    with open(os.path.join(base_dir, "rf_model.pkl"), "wb") as f:
        pickle.dump(rf.model, f)
        
    print("Training Complete. Models saved locally.")

if __name__ == "__main__":
    train_system()
