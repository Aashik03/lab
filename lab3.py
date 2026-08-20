# Rule-based classifier for credit card fraud detection
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

# Load dataset
data = pd.read_csv("creditcard.csv")


# Rule-Based Classifier
def rule_based_classifier(row):

    # Rule 1: Very high-value transaction
    if row["Amount"] > 2000:
        return 1

    # Rule 2: High-value transaction during first 6 hours
    elif row["Amount"] > 1000 and row["Time"] < 21600:
        return 1

    # Rule 3: Otherwise genuine
    else:
        return 0


# Apply rules
data["Prediction"] = data.apply(
    rule_based_classifier,
    axis=1
)


# Actual and predicted values
y_true = data["Class"]
y_pred = data["Prediction"]


# Performance metrics
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)

print("Rule-Based Classifier Performance")
print("----------------------------------")
print("Accuracy :", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("F1-Score :", round(f1, 4))


# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_pred,
        zero_division=0
    )
)


# Confusion Matrix Plot
ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Genuine", "Fraud"]
).plot()

plt.title("Rule-Based Classifier - Credit Card Fraud")
plt.tight_layout()
plt.show()