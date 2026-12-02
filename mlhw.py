
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# STEP 1: Import the dataset

data = pd.read_csv('Iris Data.csv')

print(data.head())

# STEP 2: Data Exploration

print(data.info())

print(data.describe())

print(data.isnull().sum())

print(data['species'].value_counts())

# STEP 3: Data Preprocessing

X = data.drop('species', axis=1)
y = data['species']

# STEP 4: Split the dataset

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# STEP 5: Model Building

model = DecisionTreeClassifier(random_state=42)

model.fit(X_train, y_train)

# STEP 6: Make Predictions

predictions = model.predict(X_test)

# STEP 7: Check Accuracy

accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy)

# CONCLUSION:
# The Iris dataset contains 150 rows and 5 columns.
# It has 3 different flower species.
# There are no missing values.
# The Decision Tree model was used to predict flower species.
