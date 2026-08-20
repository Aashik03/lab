#DBSCAN
import pandas as pd
import matplotlib.pyplot as plt

from mlxtend.preprocessing import TransactionEncoder
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA

# Load dataset
data = pd.read_csv("Groceries_dataset.csv")

# Create transactions
transactions = data.groupby(
    ["Member_number", "Date"]
)["itemDescription"].apply(list).tolist()

print("Number of Transactions:", len(transactions))

# One-hot encoding
te = TransactionEncoder()
te_array = te.fit(transactions).transform(transactions)

df = pd.DataFrame(
    te_array,
    columns=te.columns_
)

print("Number of Items:", df.shape[1])

# DBSCAN
dbscan = DBSCAN(
    eps=1,
    min_samples=5
)

clusters = dbscan.fit_predict(df)

# Number of clusters and noise
n_clusters = len(set(clusters)) - (1 if -1 in clusters else 0)
n_noise = (clusters == -1).sum()

print("\nDBSCAN Results")
print("Number of Clusters:", n_clusters)
print("Noise Points:", n_noise)

# Cluster counts
print("\nCluster Counts:")
print(pd.Series(clusters).value_counts().sort_index())

# PCA for visualization
pca = PCA(n_components=2)
points = pca.fit_transform(df)

# Plot
plt.figure(figsize=(8, 6))

plt.scatter(
    points[:, 0],
    points[:, 1],
    c=clusters,
    s=20
)

plt.title("DBSCAN Clustering using PCA")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.tight_layout()
plt.show()