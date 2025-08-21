
# -*- coding: utf-8 -*-
"""WineQuality Analysis"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn import svm
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE
import joblib

# Load data
data = pd.read_csv('winequality-red.csv')

# Basic data exploration
print(data.head())
print(data.tail())
print(data.shape)
print(data.info())
print(data.isnull().sum())
print(data.describe())
print(data.columns)

# Data visualization
def plot_bar(x, y, xlabel, ylabel):
    plt.bar(x, y)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.show()

plot_bar(data['quality'], data['fixed acidity'], 'Quality', 'Fixed Acidity')
plot_bar(data['quality'], data['volatile acidity'], 'Quality', 'Volatile Acidity')
plot_bar(data['quality'], data['residual sugar'], 'Quality', 'Residual Sugar')
plot_bar(data['quality'], data['chlorides'], 'Quality', 'Chlorides')
plot_bar(data['quality'], data['total sulfur dioxide'], 'Quality', 'Total Sulfur Dioxide')
plot_bar(data['quality'], data['alcohol'], 'Quality', 'Alcohol')

# Correlation matrix
plt.figure(figsize=(10, 5))
sns.heatmap(data.corr(), annot=True, fmt='.1f')
plt.show()

# Binarize target variable
data['quality'] = data['quality'].apply(lambda x: 1 if x >= 7 else 0)
print(data['quality'].value_counts())

sns.countplot(data['quality'])
plt.show()

# Store feature matrix in X and response in y
X = data.drop('quality', axis=1)
y = data['quality']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

# Apply SMOTE after splitting to avoid data leakage
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

# Feature scaling
scaler = StandardScaler()
X_train_res = scaler.fit_transform(X_train_res)
X_test = scaler.transform(X_test)

# PCA for dimensionality reduction
pca = PCA(n_components=0.90)
X_train_res = pca.fit_transform(X_train_res)
X_test = pca.transform(X_test)

# Function to train and evaluate models
def evaluate_model(model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    return accuracy, precision, recall, f1

# Define models
models = {
    'Logistic Regression': LogisticRegression(),
    'SVC': svm.SVC(),
    'KNeighbors': KNeighborsClassifier(),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'Gradient Boosting': GradientBoostingClassifier()
}

# Evaluate models
results = []
for name, model in models.items():
    accuracy, precision, recall, f1 = evaluate_model(model, X_train_res, y_train_res, X_test, y_test)
    results.append((name, accuracy, precision, recall, f1))

# Create DataFrame to display results
results_df = pd.DataFrame(results, columns=['Model', 'Accuracy', 'Precision', 'Recall', 'F1 Score'])
print(results_df)

# Plot accuracy of models
sns.barplot(x='Model', y='Accuracy', data=results_df)
plt.xticks(rotation=45)
plt.show()

# Save the best model (Random Forest in this case)
best_model = RandomForestClassifier()
best_model.fit(X_train_res, y_train_res)
joblib.dump(best_model, 'wine_quality_prediction.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(pca, 'pca.pkl')

# Load the model and predict on new data
model = joblib.load('wine_quality_prediction.pkl')

# Prediction on new data
new_data = pd.DataFrame({
    'fixed acidity': [7.3],
    'volatile acidity': [0.65],
    'citric acid': [0.00],
    'residual sugar': [1.2],
    'chlorides': [0.065],
    'free sulfur dioxide': [15.0],
    'total sulfur dioxide': [21.0],
    'density': [0.9946],
    'pH': [3.39],
    'sulphates': [0.47],
    'alcohol': [10.0]
})

new_data_scaled = pca.transform(scaler.transform(new_data))
prediction = model.predict(new_data_scaled)

if prediction[0] == 1:
    print("Good Quality Wine")
else:
    print("Bad Quality Wine")
