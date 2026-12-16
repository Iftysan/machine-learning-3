import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Load the dataset
df = pd.read_csv('water_potability.csv')  # Ensure the file path is correct

# 2. Explore the dataset
print(df.head(5))
print(df.info())
print(df.shape)
print(df.describe())

# 3. Check missing values
print("Missing values per column:")
print(df.isnull().sum())

# 4. Fill missing values
df = df.fillna(df.mean(numeric_only=True))  # Fill missing values with column means
print("Missing values after filling:")
print(df.isnull().sum())

# 5. Check Potability values
print("Potability value counts:")
print(df['Potability'].value_counts())

# 6. Data visualisation
sns.countplot(data=df, x='Potability')
plt.title("Count of Potability")
plt.show()

sns.displot(data=df, x='ph', hue='Potability', kind='kde')
plt.title("pH Distribution by Potability")
plt.show()

sns.histplot(data=df, x='ph', hue='Potability', multiple='stack')
plt.title("Stacked Histogram of pH by Potability")
plt.show()


#I did this code by myslef with help from the visual studio code  ai that completed the code for me. 
#Note:I wrote the original code myself, with some assistance from Visual Studio Code AI.
# After reviewing my work, I identified and corrected some errors in the code, 
#including the order of the train-test split, variable naming, model building and prediction steps. 
#I also corrected some of the visualisation commands and added model evaluation to check the performance of the classifiers.