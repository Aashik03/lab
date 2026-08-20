# K-means clustering for grocery transactions
import pandas as pd
import matplotlib.pyplot as plt

from mlxtend.preprocessing import TransactionEncoder
from sklearn.cluster import KMeans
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

# K-Means clustering
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(df)

# Inertia
print("\nK-Means Inertia:", kmeans.inertia_)

# Cluster counts
print("\nCluster Counts:")
print(pd.Series(clusters).value_counts().sort_index())

# PCA for visualization
pca = PCA(n_components=2)
points = pca.fit_transform(df)

# Plot clusters
plt.figure(figsize=(8, 6))

plt.scatter(
    points[:, 0],
    points[:, 1],
    c=clusters
)

plt.title("K-Means Clustering of Grocery Transactions")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.tight_layout()
plt.show()