import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load the dataset
data = pd.read_csv('Pokemon Data.csv')

# Preprocessing
data.drop('Name', axis=1, inplace=True)  # Drop the 'Name' column
data['Type 2'].fillna(value='None', inplace=True)  # Fill missing values in 'Type 2'
data = pd.get_dummies(data)  # Convert categorical variables to dummy variables

# Splitting the data into features and target
y = data.pop('Legendary')  # Target variable
x = data  # Features

# Splitting the data into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# Logistic Regression Model
LogReg = LogisticRegression(max_iter=1000)  # Initialize the model
LogReg.fit(x_train, y_train)  # Train the model

# Make predictions
ypred1 = LogReg.predict(x_test)

# Evaluate the model
accuracy = accuracy_score(y_test, ypred1)
print(f"Accuracy: {accuracy}")
