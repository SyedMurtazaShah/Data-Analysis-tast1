"""
Project 1: Data Collection & Cleaning
Downloads a sample dataset and performs data cleaning.
"""

import pandas as pd
import numpy as np
import os

# ─── 1. Load Dataset ───────────────────────────────────────────────────────────
# Using the Titanic dataset (classic beginner dataset from Kaggle / seaborn)
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
print("Loading dataset...")
df = pd.read_csv(url)
print(f"Original shape: {df.shape}")
print(f"\nFirst 5 rows:\n{df.head()}")

# ─── 2. Initial Inspection ─────────────────────────────────────────────────────
print("\n--- Dataset Info ---")
print(df.info())
print("\n--- Missing Values ---")
print(df.isnull().sum())
print("\n--- Duplicate Rows ---")
print(f"Number of duplicates: {df.duplicated().sum()}")

# ─── 3. Remove Duplicate Entries ───────────────────────────────────────────────
df = df.drop_duplicates()
print(f"\nAfter removing duplicates: {df.shape}")

# ─── 4. Handle Missing Values ──────────────────────────────────────────────────
# Age: fill with median (robust to outliers)
df['Age'] = df['Age'].fillna(df['Age'].median())

# Embarked: fill with mode (most frequent port)
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# Cabin: too many missing values (77%) — drop the column
df.drop(columns=['Cabin'], inplace=True)

print("\nMissing values after cleaning:")
print(df.isnull().sum())

# ─── 5. Fix Formatting Issues ──────────────────────────────────────────────────
# Standardize text columns
df['Name'] = df['Name'].str.strip()
df['Sex'] = df['Sex'].str.lower().str.strip()
df['Embarked'] = df['Embarked'].str.upper().str.strip()

# Convert data types
df['Survived'] = df['Survived'].astype(int)
df['Pclass'] = df['Pclass'].astype(int)

# Rename columns for clarity
df.rename(columns={
    'SibSp': 'Siblings_Spouses',
    'Parch': 'Parents_Children',
    'Pclass': 'Passenger_Class'
}, inplace=True)

# ─── 6. Save Cleaned Dataset ───────────────────────────────────────────────────
output_path = "titanic_cleaned.csv"
df.to_csv(output_path, index=False)
print(f"\nCleaned dataset saved to: {output_path}")
print(f"Final shape: {df.shape}")
print(f"\nCleaned Data Summary:\n{df.describe()}")
