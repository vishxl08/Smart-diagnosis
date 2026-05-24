import json
import os

def create_notebook():
    cells = []
    
    def add_markdown(text):
        cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in text.split("\n")]
        })
        
    def add_code(code_str):
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in code_str.split("\n")]
        })

    # Title
    add_markdown("# 🩺 Intelligent Medical Diagnosis System (ANFIS & GA)\nThis notebook combines all the AI/ML implementations into a single file for easy execution, experimentation, and training.")
    
    # 1. Imports
    add_markdown("## 1. Import Libraries")
    add_code("""import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import itertools
import random
import joblib
import pickle
import os
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score""")

    # 2. Preprocessing
    add_markdown("## 2. Data Preprocessing\nHandles filling missing zero values and scaling data using MinMaxScaler.")
    add_code("""def load_and_clean_data(filepath):
    col_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
    df = pd.read_csv(filepath, names=col_names)

    # Replace zeros with NaN
    features_with_zero_as_nan = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    df[features_with_zero_as_nan] = df[features_with_zero_as_nan].replace(0, np.nan)
    
    # Impute missing
    for col in features_with_zero_as_nan:
        df[col] = df[col].fillna(df[col].median())
        
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    
    scaler = MinMaxScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    
    return X_scaled, y, scaler

def get_feature_names():
    return ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
            'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']""")

    # 3. GA
    add_markdown("## 3. Genetic Algorithm (Feature Selection)\nOptimizes the inputs to select only the most relevant vital signs.")
    add_code("""class FeatureSelectionGA:
    def __init__(self, X, y, pop_size=20, num_generations=10, mutation_rate=0.05):
        self.X = X if isinstance(X, np.ndarray) else X.values
        self.y = y if isinstance(y, np.ndarray) else y.values
        self.pop_size = pop_size
        self.num_generations = num_generations
        self.mutation_rate = mutation_rate
        self.num_features = self.X.shape[1]
        self.clf = DecisionTreeClassifier(max_depth=5, random_state=42)
        
        self.best_chromosome = None
        self.best_fitness = -1

    def init_population(self):
        pop = np.random.randint(2, size=(self.pop_size, self.num_features))
        for p in pop:
            if p.sum() == 0:
                p[np.random.randint(0, self.num_features)] = 1
        return pop

    def fitness(self, chromosome):
        if chromosome.sum() == 0:
            return 0.0
        X_selected = self.X[:, chromosome == 1]
        scores = cross_val_score(self.clf, X_selected, self.y, cv=3, scoring='accuracy')
        acc = scores.mean()
        penalty = 0.001 * chromosome.sum()
        return acc - penalty

    def crossover(self, parent1, parent2):
        child = np.copy(parent1)
        mask = np.random.rand(self.num_features) > 0.5
        child[mask] = parent2[mask]
        if child.sum() == 0:
            child[np.random.randint(0, self.num_features)] = 1
        return child

    def mutate(self, chromosome):
        for i in range(self.num_features):
            if random.random() < self.mutation_rate:
                chromosome[i] = 1 - chromosome[i]
        if chromosome.sum() == 0:
            chromosome[np.random.randint(0, self.num_features)] = 1
        return chromosome

    def run(self):
        population = self.init_population()
        for generation in range(self.num_generations):
            fitness_scores = [self.fitness(chrom) for chrom in population]
            best_idx = np.argmax(fitness_scores)
            if fitness_scores[best_idx] > self.best_fitness:
                self.best_fitness = fitness_scores[best_idx]
                self.best_chromosome = population[best_idx].copy()
                
            print(f"Gen {generation+1}/{self.num_generations} - Best Fitness: {self.best_fitness:.4f}")
            
            new_population = []
            for _ in range(self.pop_size):
                i, j = np.random.randint(0, self.pop_size, 2)
                parent1 = population[i] if fitness_scores[i] > fitness_scores[j] else population[j]
                
                i, j = np.random.randint(0, self.pop_size, 2)
                parent2 = population[i] if fitness_scores[i] > fitness_scores[j] else population[j]
                
                child = self.crossover(parent1, parent2)
                child = self.mutate(child)
                new_population.append(child)
                
            population = np.array(new_population)
        print(f"Best selected feature mask: {self.best_chromosome}")
        return self.best_chromosome""")

    # 4. Fuzzy System
    add_markdown("## 4. Fuzzy System & ANFIS Components\nContains PyTorch-based fuzzy logic layers and the neuro-fuzzy rule training logic.")
    add_code("""class GaussianMembership(nn.Module):
    def __init__(self, num_features, num_mfs):
        super(GaussianMembership, self).__init__()
        self.num_features = num_features
        self.num_mfs = num_mfs
        init_centers = torch.linspace(0.1, 0.9, num_mfs).unsqueeze(0).repeat(num_features, 1)
        self.centers = nn.Parameter(init_centers)
        init_sigmas = torch.ones(num_features, num_mfs) * 0.2
        self.sigmas = nn.Parameter(init_sigmas)

    def forward(self, x):
        batch_size = x.shape[0]
        x_expanded = x.unsqueeze(2).expand(batch_size, self.num_features, self.num_mfs)
        sigmas_clamped = torch.clamp(self.sigmas, min=1e-4)
        mfs = torch.exp(-torch.pow((x_expanded - self.centers) / sigmas_clamped, 2))
        return mfs

class ANFIS(nn.Module):
    def __init__(self, num_features, num_mfs=3):
        super(ANFIS, self).__init__()
        self.num_features = num_features
        self.num_mfs = num_mfs
        self.fuzzify = GaussianMembership(num_features, num_mfs)
        self.rules = list(itertools.product(range(num_mfs), repeat=num_features))
        self.num_rules = len(self.rules)
        print(f"ANFIS initialized with {self.num_rules} rules.")
        self.consequents = nn.Parameter(torch.randn(self.num_rules, 1))

    def forward(self, x):
        batch_size = x.shape[0]
        mfs = self.fuzzify(x)
        firing_strengths = torch.empty((batch_size, self.num_rules), device=x.device)
        for rule_idx, rule in enumerate(self.rules):
            rule_eval = mfs[:, 0, rule[0]]
            for feat_idx in range(1, self.num_features):
                rule_eval = rule_eval * mfs[:, feat_idx, rule[feat_idx]]
            firing_strengths[:, rule_idx] = rule_eval
            
        sum_firing = torch.sum(firing_strengths, dim=1, keepdim=True)
        normalized_firing = firing_strengths / torch.clamp(sum_firing, min=1e-8)
        output = torch.matmul(normalized_firing, self.consequents)
        return torch.sigmoid(output)

def train_anfis(model, X_train, y_train, epochs=150, lr=0.01):
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    X_tensor = torch.FloatTensor(X_train)
    y_tensor = torch.FloatTensor(y_train).view(-1, 1)
    
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        outputs = model(X_tensor)
        loss = criterion(outputs, y_tensor)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 50 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")
    return model""")

    # 5. Baseline
    add_markdown("## 5. Random Forest ML Baseline")
    add_code("""class BaselineRF:
    def __init__(self, random_state=42):
        self.model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=random_state)
        
    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)
        
    def evaluate(self, X_test, y_test):
        y_pred = self.model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        return {"Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1}
        
    def predict_proba(self, X):
        return self.model.predict_proba(X)""")

    # 6. Execution Loop
    add_markdown("## 6. Execution and Evaluation Loop\nRun the cell below to perform exactly what `main.py` did: Clean data, select features, train both baselines and ANFIS, evaluate and save model weights to `.pkl` and `.pth` formats for the Streamlit dashboard.")
    add_code("""# 1. Load Data
print("Loading Data...")
X, y, scaler = load_and_clean_data("data/diabetes.csv")
print(f"Dataset shape: {X.shape}")

# 2. GA Execution
print("\\nRunning Feature Selection...")
ga = FeatureSelectionGA(X, y, pop_size=10, num_generations=5)
best_features_mask = ga.run()

selected_indices = np.where(best_features_mask == 1)[0]
if len(selected_indices) > 5:
    temp_rf = RandomForestClassifier(random_state=42).fit(X.iloc[:, selected_indices], y)
    importances = temp_rf.feature_importances_
    top_4 = np.argsort(importances)[::-1][:4]
    selected_indices = selected_indices[top_4]

X_selected = X.iloc[:, selected_indices]
feature_names = get_feature_names()
selected_feature_names = [feature_names[i] for i in selected_indices]
print(f"Selected Features ({len(selected_indices)}):", selected_feature_names)

X_train, X_test, y_train, y_test = train_test_split(X_selected, y, test_size=0.2, random_state=42)

# 3. Train Baseline
print("\\nTraining Random Forest...")
rf = BaselineRF()
rf.train(X_train, y_train)
rf_results = rf.evaluate(X_test, y_test)
print("RF Results:", rf_results)

# 4. Train ANFIS
print("\\nTraining ANFIS...")
num_mfs = 3 if len(selected_indices) <= 4 else 2
anfis_model = ANFIS(num_features=len(selected_indices), num_mfs=num_mfs)

trained_anfis = train_anfis(anfis_model, X_train.values, y_train.values, epochs=150, lr=0.01)

trained_anfis.eval()
with torch.no_grad():
    y_pred_prob = trained_anfis(torch.FloatTensor(X_test.values)).numpy().flatten()
    y_pred = (y_pred_prob > 0.5).astype(int)
    anfis_acc = accuracy_score(y_test, y_pred)
    anfis_prec = precision_score(y_test, y_pred, zero_division=0)
    anfis_rec = recall_score(y_test, y_pred, zero_division=0)
    anfis_f1 = f1_score(y_test, y_pred, zero_division=0)
    print("ANFIS Results:")
    print({"Accuracy": anfis_acc, "Precision": anfis_prec, "Recall": anfis_rec, "F1": anfis_f1})

# 5. Saving
meta = {
    "selected_indices": selected_indices,
    "selected_feature_names": selected_feature_names,
    "num_mfs": num_mfs,
    "rf_results": rf_results,
    "anfis_results": {"Accuracy": anfis_acc, "Precision": anfis_prec, "Recall": anfis_rec, "F1": anfis_f1}
}

torch.save(trained_anfis.state_dict(), "anfis_weights.pth")
joblib.dump(scaler, "scaler.pkl")
with open("model_meta.pkl", "wb") as f:
    pickle.dump(meta, f)
with open("rf_model.pkl", "wb") as f:
    pickle.dump(rf.model, f)
    
print("\\nAll models saved successfully! You can now start the Streamlit Dashboard app.")""")

    notebook_dict = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.10"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }

    with open("d:/Soft_project/medical_diagnosis_project/Medical_Diagnosis_Training.ipynb", "w", encoding="utf-8") as f:
        json.dump(notebook_dict, f, indent=2)
    print("Notebook created successfully.")

if __name__ == "__main__":
    create_notebook()
