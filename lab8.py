# Hierarchical Clustering for grocery transactions
import pandas as pd
import matplotlib.pyplot as plt

from mlxtend.preprocessing import TransactionEncoder
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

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

# Agglomerative Hierarchical Clustering
model = AgglomerativeClustering(
    n_clusters=3,
    linkage="ward"
)

clusters = model.fit_predict(df)

# Cluster counts
print("\nCluster Counts:")
print(
    pd.Series(clusters)
    .value_counts()
    .sort_index()
)

# Dendrogram using a sample
sample = df.sample(
    n=100,
    random_state=42
)

Z = linkage(
    sample,
    method="ward"
)

plt.figure(figsize=(12, 6))

dendrogram(
    Z,
    truncate_mode="lastp",
    p=20
)

plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Cluster / Data Points")
plt.ylabel("Distance")

plt.tight_layout()
plt.show()