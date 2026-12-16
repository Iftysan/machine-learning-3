import numpy as np 
import pandas as pd 
import seaborn as sns 
import matplotlib.pyplot as plt 

df = pd.read_csv('water_potability.csv')
df.head(5)
df.info()
df.shape
df.describe()

df.isnull().sum()
df.fillna(df.mean(), inplace=True)

