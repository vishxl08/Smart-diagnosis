import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler

def load_and_clean_data(filepath):
    # Pima Indians Diabetes Dataset columns
    col_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
    try:
        df = pd.read_csv(filepath, names=col_names)
    except FileNotFoundError:
        import os
        pwd = os.getcwd()
        print(f"Error: {filepath} not found from {pwd}")
        return None, None, None

    # Replace zeros with NaN for features where 0 makes no biological sense
    features_with_zero_as_nan = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    df[features_with_zero_as_nan] = df[features_with_zero_as_nan].replace(0, np.nan)
    
    # Impute missing values with the median of the respective columns
    for col in features_with_zero_as_nan:
        # Avoid inplace=True due to FutureWarnings in newer pandas APIs
        df[col] = df[col].fillna(df[col].median())
        
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    
    # Scale features - using MinMaxScaler to keep values mostly positive and within a set range which helps Fuzzy systems
    scaler = MinMaxScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    
    return X_scaled, y, scaler

def get_feature_names():
    return ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
            'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']

if __name__ == "__main__":
    X, y, s = load_and_clean_data("../data/diabetes.csv")
    if X is not None:
        print("Data shape after scaling:", X.shape)
        print("Missing values:", X.isnull().sum().sum())
        print("Classes distribution:\n", y.value_counts())
