# ==============================================================
# Assignment: Analyzing Data with Pandas and Visualizing Results
# Dataset: Iris (from seaborn)
# ==============================================================

# --- Import Libraries ---
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------------------------
# Task 1: Load and Explore the Dataset
# --------------------------------------------------------------

# Load the Iris dataset directly from seaborn
df = sns.load_dataset("iris")

print("✅ Dataset loaded successfully!\n")

# Display first few rows
print("📌 First 5 rows of the dataset:")
print(df.head(), "\n")

# Explore structure
print("📌 Dataset Info:")
print(df.info(), "\n")

# Check for missing values
print("📌 Missing values per column:")
print(df.isnull().sum(), "\n")

# No missing values in this dataset, but if there were:
df = df.dropna()
print("✅ Dataset cleaned (no missing values found).")

# --------------------------------------------------------------
# Task 2: Basic Data Analysis
# --------------------------------------------------------------

# Descriptive statistics
print("\n📊 Basic Statistics:")
print(df.describe(), "\n")

# Grouping: average petal length by species
grouped = df.groupby("species")["petal_length"].mean()
print("📌 Average Petal Length per Species:")
print(grouped, "\n")

# --------------------------------------------------------------
# Task 3: Data Visualization
# --------------------------------------------------------------

sns.set(style="whitegrid")

# 1. Line Chart – sepal length trend (just plotting index vs value)
plt.figure(figsize=(8, 5))
plt.plot(df.index, df["sepal_length"], marker="o", linestyle="-")
plt.title("Sepal Length Trend Across Samples")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.show()

# 2. Bar Chart – average petal length per species
plt.figure(figsize=(7, 5))
sns.barplot(data=df, x="species", y="petal_length", ci=None, palette="viridis")
plt.title("Average Petal Length by Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram – distribution of sepal width
plt.figure(figsize=(7, 5))
plt.hist(df["sepal_width"], bins=10, color="skyblue", edgecolor="black")
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot – sepal length vs petal length
plt.figure(figsize=(7, 5))
sns.scatterplot(data=df, x="sepal_length", y="petal_length", hue="species", palette="deep")
plt.title("Sepal Length vs Petal Length by Species")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()

# --------------------------------------------------------------
# Findings & Observations
# --------------------------------------------------------------
print("\n📌 Observations:")
print("- Dataset has", df.shape[0], "rows and", df.shape[1], "columns.")
print("- Descriptive statistics show petal length varies the most among features.")
print("- Setosa species generally has smaller petal lengths compared to Versicolor and Virginica.")
print("- Scatter plot shows clear separation of Setosa from the other species based on sepal and petal length.")
