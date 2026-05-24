# Intelligent Medical Diagnosis System 🩺

An AI-powered clinical decision support system that combines Adaptive Neuro-Fuzzy Inference System (ANFIS) with Genetic Algorithm-based feature selection for accurate disease risk diagnosis. This system uses fuzzy logic to model medical uncertainty while leveraging machine learning for robust predictions.

## 🌟 Features

- **ANFIS Architecture**: Adaptive Neuro-Fuzzy Inference System combining neural networks and fuzzy logic
- **Genetic Algorithm Feature Selection**: Optimizes input features to identify the most relevant vital signs
- **Random Forest Baseline**: Traditional ML model for performance comparison
- **Interactive Streamlit Dashboard**: User-friendly web interface for real-time predictions
- **Dual Model Comparison**: Compare fuzzy logic-based predictions with ML baseline
- **Clinical Interpretation**: Provides risk severity analysis with medical context
- **Data Preprocessing**: Automated handling of missing values and feature scaling
- **Model Persistence**: Save and load trained models for deployment

## 📁 Project Structure

```
medical-diagnosis-project/
├── app/
│   └── streamlit_app.py          # Interactive web dashboard
├── fuzzy_system/
│   ├── anfis_model.py            # ANFIS neural-fuzzy architecture
│   └── membership.py             # Gaussian membership functions
├── optimization/
│   └── genetic_algo.py           # Genetic algorithm for feature selection
├── preprocessing/
│   └── clean_data.py             # Data cleaning and scaling utilities
├── ml_baseline/
│   └── random_forest.py          # Random Forest baseline model
├── data/
│   └── diabetes.csv              # Pima Indians Diabetes dataset
├── main.py                       # Main training pipeline
├── create_notebook.py            # Jupyter notebook generator
├── Medical_Diagnosis_Training.ipynb  # Interactive training notebook
├── requirements.txt              # Python dependencies
├── anfis_weights.pth             # Trained ANFIS model weights
├── rf_model.pkl                  # Trained Random Forest model
├── scaler.pkl                    # Feature scaler
└── model_meta.pkl                # Model metadata and selected features
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (optional, for faster training)

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd medical-diagnosis-project

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Training the System

Train the models using the main pipeline:

```bash
python main.py
```

This will:
1. Load and clean the diabetes dataset
2. Run Genetic Algorithm for feature selection
3. Train Random Forest baseline
4. Train ANFIS neuro-fuzzy model
5. Evaluate both models
6. Save all models and metadata

### Running the Dashboard

Start the Streamlit web application:

```bash
streamlit run app/streamlit_app.py
```

The dashboard will open in your browser at `http://localhost:8501`

## 🔬 Methodology

### 1. Data Preprocessing
- Handles missing values by replacing zeros with median imputation
- Applies MinMaxScaler for feature normalization
- Uses Pima Indians Diabetes dataset with 8 medical features

### 2. Genetic Algorithm Feature Selection
- Population-based optimization to select optimal features
- Fitness function based on cross-validation accuracy
- Crossover and mutation operations for exploration
- Automatically trims to top features to prevent rule explosion

### 3. ANFIS Architecture
- **Gaussian Membership Functions**: Fuzzifies input features
- **Rule Generation**: Creates fuzzy rules from MF combinations
- **Neural Learning**: Backpropagation optimizes membership parameters
- **Defuzzification**: Weighted average for crisp output

### 4. Random Forest Baseline
- Ensemble of decision trees
- Provides comparison metric
- Used for feature importance ranking

## 📊 Model Performance

The system achieves competitive performance on the diabetes dataset:

| Metric | ANFIS (Neuro-Fuzzy) | Random Forest (Baseline) |
|--------|---------------------|--------------------------|
| Accuracy | ~75-80% | ~75-80% |
| Precision | ~70-75% | ~70-75% |
| Recall | ~60-70% | ~60-70% |
| F1 Score | ~65-72% | ~65-72% |

*Note: Actual performance may vary based on feature selection and training parameters*

## 🎯 Usage Example

### Python API

```python
import pickle
import joblib
import torch
import pandas as pd
from fuzzy_system.anfis_model import ANFIS

# Load trained models
with open('model_meta.pkl', 'rb') as f:
    meta = pickle.load(f)
scaler = joblib.load('scaler.pkl')
with open('rf_model.pkl', 'rb') as f:
    rf_model = pickle.load(f)

# Load ANFIS
anfis = ANFIS(num_features=len(meta['selected_indices']), 
              num_mfs=meta['num_mfs'])
anfis.load_state_dict(torch.load('anfis_weights.pth'))
anfis.eval()

# Prepare input
patient_data = {
    'Pregnancies': 2,
    'Glucose': 120,
    'BloodPressure': 70,
    'SkinThickness': 20,
    'Insulin': 80,
    'BMI': 25.0,
    'DiabetesPedigreeFunction': 0.5,
    'Age': 33
}
input_df = pd.DataFrame([patient_data])
scaled_input = scaler.transform(input_df)

# Select GA-optimized features
selected_input = scaled_input[:, meta['selected_indices']]

# Predict
with torch.no_grad():
    risk_prob = anfis(torch.FloatTensor(selected_input)).item()
    
print(f"Diabetes Risk: {risk_prob*100:.2f}%")
```

### Streamlit Dashboard

1. Open the dashboard in your browser
2. Enter patient vitals in the sidebar
3. Click "Predict Disease Risk"
4. View ANFIS and Random Forest predictions
5. Read clinical interpretation

## 🏗️ Architecture Highlights

### Neuro-Fuzzy Hybrid System
Combines the interpretability of fuzzy logic with the learning capability of neural networks:
- **Fuzzy Layer**: Converts crisp inputs to linguistic variables
- **Rule Layer**: Applies fuzzy IF-THEN rules
- **Output Layer**: Defuzzifies to produce probability scores

### Genetic Algorithm Optimization
Evolutionary approach to feature selection:
- **Selection**: Tournament selection based on fitness
- **Crossover**: Single-point crossover between parents
- **Mutation**: Bit-flip mutation for diversity
- **Elitism**: Preserves best solutions across generations

## 📝 Dataset

This project uses the **Pima Indians Diabetes Dataset**:
- 768 female patients of Pima Indian heritage
- 8 medical features (glucose, blood pressure, BMI, etc.)
- Binary classification (diabetes: 0/1)
- Available in the `data/` directory

## 🔧 Configuration

### Training Parameters (main.py)
- GA Population Size: 10
- GA Generations: 5
- ANFIS Epochs: 150
- Learning Rate: 0.01
- Test Split: 20%

### ANFIS Parameters
- Number of Membership Functions: 2-3 (auto-adjusted)
- Membership Function Type: Gaussian
- Optimization: Adam optimizer
- Loss Function: Binary Cross-Entropy

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Additional datasets (heart disease, cancer, etc.)
- Alternative fuzzy membership functions
- Ensemble methods combining ANFIS with other models
- Enhanced visualization and explainability features
- Mobile application interface

## 📧 Contact

For questions or suggestions, please open an issue on the GitHub repository.

## 📄 License

This project is open source and available for educational and research purposes.

## ⚠️ Disclaimer

This system is a clinical decision support tool and should not replace professional medical diagnosis. Always consult with qualified healthcare professionals for medical decisions.
