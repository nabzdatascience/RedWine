import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load the model, scaler, and PCA
model = joblib.load('wine_quality_prediction.pkl')
scaler = joblib.load('scaler.pkl')
pca = joblib.load('pca.pkl')

# Streamlit app title
st.title('Wine Quality Prediction')

# Input fields for wine features
fixed_acidity = st.number_input('Fixed Acidity', min_value=0.0, max_value=20.0, value=7.3)
volatile_acidity = st.number_input('Volatile Acidity', min_value=0.0, max_value=2.0, value=0.65)
citric_acid = st.number_input('Citric Acid', min_value=0.0, max_value=1.0, value=0.0)
residual_sugar = st.number_input('Residual Sugar', min_value=0.0, max_value=20.0, value=1.2)
chlorides = st.number_input('Chlorides', min_value=0.0, max_value=0.2, value=0.065)
free_sulfur_dioxide = st.number_input('Free Sulfur Dioxide', min_value=0.0, max_value=100.0, value=15.0)
total_sulfur_dioxide = st.number_input('Total Sulfur Dioxide', min_value=0.0, max_value=400.0, value=21.0)
density = st.number_input('Density', min_value=0.0, max_value=2.0, value=0.9946)
pH = st.number_input('pH', min_value=0.0, max_value=14.0, value=3.39)
sulphates = st.number_input('Sulphates', min_value=0.0, max_value=2.0, value=0.47)
alcohol = st.number_input('Alcohol', min_value=0.0, max_value=20.0, value=10.0)

# Prepare the input data for prediction
input_data = pd.DataFrame({
    'fixed acidity': [fixed_acidity],
    'volatile acidity': [volatile_acidity],
    'citric acid': [citric_acid],
    'residual sugar': [residual_sugar],
    'chlorides': [chlorides],
    'free sulfur dioxide': [free_sulfur_dioxide],
    'total sulfur dioxide': [total_sulfur_dioxide],
    'density': [density],
    'pH': [pH],
    'sulphates': [sulphates],
    'alcohol': [alcohol]
})

# Scale and apply PCA to the input data
input_data_scaled = pca.transform(scaler.transform(input_data))

# Predict the quality
prediction = model.predict(input_data_scaled)

# Display the prediction
if st.button('Predict'):
    if prediction[0] == 1:
        st.success("Good Quality Wine")
    else:
        st.error("Bad Quality Wine")
