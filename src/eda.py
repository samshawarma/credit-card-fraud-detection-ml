import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#this is to read the dataset
df = pd.read_csv("data/raw/creditcard.csv")

#this shows basic information
print("Total rows and columns:",df.shape)
print("\nFirst 5 rows of data:")
print(df.head())

print("\nInformation about columns:")
print(df.info())

print("\nFraud vs Non-Fraud count:")
print(df["Class"].value_counts())

#this draws a simple graph
sns.countplot(x="Class",data=df)
plt.title("Fraud vs Non-Fraud transactions")
plt.show() 