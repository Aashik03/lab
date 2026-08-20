# Data preprocessing and data exploration for Titanic dataset
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("test_data.csv")

print("Original Shape:", df.shape)

# Basic information
print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

print("\nStatistical Summary:")
print(df.describe())

# Remove unnecessary columns
drop_cols = [
    "Unnamed: 0",
    "Family_size",
    "Pclass_1", "Pclass_2", "Pclass_3",
    "Title_1", "Title_2", "Title_3", "Title_4",
    "Emb_1", "Emb_2", "Emb_3"
]

df.drop(columns=drop_cols, inplace=True, errors="ignore")

# Convert Age and Fare
df["Age"] = (df["Age"] * 100).astype(int)
df["Fare"] = (df["Fare"] * 100).astype(int)

# IQR outlier detection and removal
for column in ["Age", "Fare"]:

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df[
        (df[column] < lower) |
        (df[column] > upper)
    ]

    print("\n", "=" * 40)
    print(column, "OUTLIER ANALYSIS")
    print("=" * 40)

    print("Q1:", Q1)
    print("Q3:", Q3)
    print("IQR:", IQR)
    print("Lower Bound:", lower)
    print("Upper Bound:", upper)
    print("Number of Outliers:", len(outliers))

    # Remove outliers
    df = df[
        (df[column] >= lower) &
        (df[column] <= upper)
    ]

# Reset index
df.reset_index(drop=True, inplace=True)

# Save cleaned dataset
df.to_csv("titanic_final_preprocessed.csv", index=False)

print("\nFinal Shape:", df.shape)
print("Final dataset exported successfully!")

# Age distribution
plt.figure(figsize=(7, 5))
plt.hist(df["Age"].dropna(), bins=20)
plt.title("Age Distribution After Preprocessing")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# Fare distribution
plt.figure(figsize=(7, 5))
plt.hist(df["Fare"].dropna(), bins=20)
plt.title("Fare Distribution After Preprocessing")
plt.xlabel("Fare")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()