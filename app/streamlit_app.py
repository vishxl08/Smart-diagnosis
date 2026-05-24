import streamlit as st
import pandas as pd
import numpy as np
import torch
import joblib
import pickle
import os
import sys

# Ensure local imports work
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from fuzzy_system.anfis_model import ANFIS
except:
    pass # Will handle missing import gracefully if not yet fully loaded

st.set_page_config(page_title="Intelligent Medical Diagnosis", layout="wide")

@st.cache_resource
def load_assets():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    meta_path = os.path.join(base_dir, "model_meta.pkl")
    scaler_path = os.path.join(base_dir, "scaler.pkl")
    anfis_path = os.path.join(base_dir, "anfis_weights.pth")
    rf_path = os.path.join(base_dir, "rf_model.pkl")
    
    if not all([os.path.exists(p) for p in [meta_path, scaler_path, anfis_path, rf_path]]):
        return None, None, None, None
        
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    scaler = joblib.load(scaler_path)
    with open(rf_path, "rb") as f:
        rf_model = pickle.load(f)
        
    num_features = len(meta["selected_indices"])
    anfis_model = ANFIS(num_features=num_features, num_mfs=meta["num_mfs"])
    anfis_model.load_state_dict(torch.load(anfis_path))
    anfis_model.eval()
    
    return meta, scaler, rf_model, anfis_model

st.title("🩺 Intelligent Medical Diagnosis System")
st.markdown("""
Welcome to the AI-driven Clinical Decision Support System. 
This dashboard utilizes **Adaptive Neuro-Fuzzy Inference System (ANFIS)** and **Genetic Algorithm** selected features to help diagnose disease risk severity from patient vitals.
""")

meta, scaler, rf_model, anfis_model = load_assets()

if not meta:
    st.warning("Models not trained yet! Please run `python main.py` in the terminal first to train the system.")
    st.stop()

# --- SIDEBAR: Input Form ---
st.sidebar.header("Patient Vitals")
# Pima features: 'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'
# We have to input all to scale correctly, but only the GA-selected features are passed to ANFIS.

def get_input(label, min_val, max_val, default):
    return st.sidebar.number_input(label, min_value=float(min_val), max_value=float(max_val), value=float(default))

feature_inputs = {}
feature_inputs['Pregnancies'] = get_input("Number of Pregnancies", 0, 20, 1)
feature_inputs['Glucose'] = get_input("Glucose Level", 0, 300, 120)
feature_inputs['BloodPressure'] = get_input("Blood Pressure", 0, 200, 70)
feature_inputs['SkinThickness'] = get_input("Skin Thickness", 0, 100, 20)
feature_inputs['Insulin'] = get_input("Insulin", 0, 1000, 80)
feature_inputs['BMI'] = get_input("BMI", 0.0, 100.0, 25.0)
feature_inputs['DiabetesPedigreeFunction'] = get_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
feature_inputs['Age'] = get_input("Age", 0, 120, 33)

input_df = pd.DataFrame([feature_inputs])

st.sidebar.markdown("---")
predict_col = st.sidebar.button("Predict Disease Risk", use_container_width=True)

# --- MAIN DASHBOARD ---
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Selected Features (GA)")
    st.write("The Genetic Algorithm identified these features as the most optimal for accurate diagnosis:")
    for f in meta['selected_feature_names']:
        st.markdown(f"- `{f}`")

with col2:
    st.subheader("System Performance & Comparison")
    perf_df = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
        "ANFIS (Neuro-Fuzzy)": [
            meta['anfis_results']['Accuracy'],
            meta['anfis_results']['Precision'],
            meta['anfis_results']['Recall'],
            meta['anfis_results']['F1']
        ],
        "Random Forest (Baseline)": [
            meta['rf_results']['Accuracy'],
            meta['rf_results']['Precision'],
            meta['rf_results']['Recall'],
            meta['rf_results']['F1']
        ]
    })
    st.dataframe(perf_df.style.format({
        "ANFIS (Neuro-Fuzzy)": "{:.2%}",
        "Random Forest (Baseline)": "{:.2%}"
    }))

if predict_col:
    st.markdown("---")
    st.header("Prediction Results")
    
    # Preprocess User Input
    scaled_input = pd.DataFrame(scaler.transform(input_df), columns=input_df.columns)
    
    # Filter only GA features
    selected_indices = meta['selected_indices']
    anfis_input = scaled_input.iloc[:, selected_indices]
    
    # ANFIS Prediction
    with torch.no_grad():
        x_tensor = torch.FloatTensor(anfis_input.values)
        risk_prob = anfis_model(x_tensor).item()
        
    # Baseline Prediction
    # RF takes the selected features as trained in main.py
    rf_prob = rf_model.predict_proba(anfis_input)[:, 1][0]
    
    risk_level = "Low"
    color = "green"
    if risk_prob > 0.4:
        risk_level = "Medium"
        color = "orange"
    if risk_prob > 0.7:
        risk_level = "High"
        color = "red"
        
    res_col1, res_col2 = st.columns(2)
    
    with res_col1:
        st.info("### Fuzzy Logic Based (ANFIS)")
        st.metric("Risk Severity Score", f"{risk_prob*100:.2f}%")
        st.markdown(f"#### Diagnosis Risk: <span style='color:{color}'>{risk_level}</span>", unsafe_allow_html=True)
        
    with res_col2:
        st.info("### Machine Learning (Random Forest)")
        st.metric("Risk Severity Score", f"{rf_prob*100:.2f}%")
        rf_risk = "High" if rf_prob > 0.5 else "Low"
        rf_color = "red" if rf_risk == "High" else "green"
        st.markdown(f"#### Diagnosis Risk: <span style='color:{rf_color}'>{rf_risk}</span>", unsafe_allow_html=True)

    # Output detailed severity analysis
    st.markdown("### Clinical Interpretation")
    if risk_level == "High":
        st.error("The system detected a **HIGH** likelihood of the disease based on the interactions of your input variables (e.g., elevated glucose or blood pressure combined with family history). Immediate clinical screening is advised.")
    elif risk_level == "Medium":
        st.warning("The system detected a **MEDIUM** risk level. While not critical, certain parameters are outside the ideal healthy range. Lifestyle changes and regular monitoring are recommended.")
    else:
        st.success("The system detected a **LOW** risk level. Your parameters appear to be heavily weighted towards the healthy fuzzy sets. Continue regular checkups.")
