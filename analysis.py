
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create output folders
os.makedirs("data/processed", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# Load real dataset
df = pd.read_csv("data/student-mat.csv", sep=";")

print("\n========== DATASET OVERVIEW ==========")
print("Shape:", df.shape)
print("\nFirst 5 Records:")
print(df.head())

# Data information
print("\n========== DATA INFORMATION ==========")
df.info()

# Missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# Duplicate records
print("\nDuplicate records:", df.duplicated().sum())

# Remove duplicates
df = df.drop_duplicates()

# Check numerical statistics
print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

# Create average grade
df["Average_Grade"] = df[["G1", "G2", "G3"]].mean(axis=1)

# Performance categories
df["Performance"] = pd.cut(
    df["G3"],
    bins=[-1, 9, 14, 20],
    labels=["Needs Improvement", "Average", "Excellent"]
)

# Save cleaned dataset
df.to_csv(
    "data/processed/student_cleaned.csv",
    index=False
)

# ========== EDA VISUALIZATIONS ==========

sns.set_theme(style="whitegrid")

# 1. Grade distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["G3"], bins=15, kde=True)
plt.title("Distribution of Final Student Grades")
plt.xlabel("Final Grade")
plt.ylabel("Number of Students")
plt.savefig("outputs/grade_distribution.png")
plt.close()

# 2. Study time vs final grade
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="studytime", y="G3")
plt.title("Study Time vs Final Grade")
plt.savefig("outputs/studytime_analysis.png")
plt.close()

# 3. Gender-wise performance
plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x="sex", y="G3")
plt.title("Gender-wise Academic Performance")
plt.savefig("outputs/gender_analysis.png")
plt.close()

# 4. Absences vs final grade
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="absences", y="G3")
plt.title("Absences vs Final Grade")
plt.savefig("outputs/attendance_analysis.png")
plt.close()

# 5. Correlation heatmap
numeric_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(13, 9))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Student Dataset Correlation Heatmap")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png")
plt.close()

# ========== KEY INSIGHTS ==========

print("\n========== KEY INSIGHTS ==========")

print("Average Final Grade:", round(df["G3"].mean(), 2))
print("Highest Final Grade:", df["G3"].max())
print("Lowest Final Grade:", df["G3"].min())

print("\nAverage grade by gender:")
print(df.groupby("sex", observed=True)["G3"].mean())

print("\nAverage grade by study time:")
print(df.groupby("studytime", observed=True)["G3"].mean())

print("\nPerformance categories:")
print(df["Performance"].value_counts())

print("\nAnalysis completed successfully!")
print("Cleaned dataset: data/processed/student_cleaned.csv")
print("Charts saved inside: outputs/")
