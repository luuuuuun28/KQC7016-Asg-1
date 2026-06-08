import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.decomposition import PCA

RANDOM_STATE = 42
sns.set_theme(style="whitegrid")
pd.set_option('display.max_columns', None)
# 1. Recombine train and test into a single feature matrix for clustering
artifacts = joblib.load("preprocessed_artifacts.joblib")
X = pd.concat([artifacts["X_train"], artifacts["X_test"]], axis=0)
y_full = pd.concat([artifacts["y_train"], artifacts["y_test"]], axis=0)

# 2. Elbow + silhouette to choose K
k_values = range(2, 11)
inertias, silhouettes = [], []
for k in k_values:
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
    labels = km.fit_predict(X)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X, labels))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(list(k_values), inertias, marker="o")
axes[0].set(xlabel="K", ylabel="Within-Cluster SSE", title="Elbow Method")
axes[1].plot(list(k_values), silhouettes, marker="o", color="seagreen")
axes[1].set(xlabel="K", ylabel="Silhouette Score", title="Silhouette Analysis")
plt.tight_layout()
plt.savefig("fig9_elbow_silhouette.png", dpi=150); plt.show()

# 3. Fit K-means with the chosen K (update based on the plots above)
K_OPTIMAL = 3
kmeans = KMeans(n_clusters=K_OPTIMAL, random_state=RANDOM_STATE, n_init=50)
cluster_labels = kmeans.fit_predict(X)
sil = silhouette_score(X, cluster_labels)
print(f"K = {K_OPTIMAL}, silhouette score = {sil:.4f}")

# 4. Cluster profile and disease prevalence
profile = X.copy()
profile["cluster"] = cluster_labels
profile["HeartDisease"] = y_full.values

cluster_means = profile.groupby("cluster").mean().round(3)
summary = pd.DataFrame({
    "size": profile.groupby("cluster").size(),
    "disease_prevalence": profile.groupby("cluster")["HeartDisease"].mean().round(3),
})
print(cluster_means); print(summary)
cluster_means.to_csv("cluster_profile_means.csv")
summary.to_csv("cluster_summary.csv")

# 5. Heatmap of standardized cluster means
plt.figure(figsize=(10, 5))
sns.heatmap(cluster_means.drop(columns=["HeartDisease"]).T,
            annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title(f"Cluster Profile Means (K = {K_OPTIMAL})")
plt.xlabel("Cluster"); plt.tight_layout()
plt.savefig("fig10_cluster_profiles.png", dpi=150); plt.show()

# 6. PCA 2D projection
pca = PCA(n_components=2, random_state=RANDOM_STATE)
X_pca = pca.fit_transform(X)
explained = pca.explained_variance_ratio_.sum()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=cluster_labels,
                palette="Set1", s=40, alpha=0.7, ax=axes[0])
axes[0].set(title=f"Clusters in PCA Space ({explained*100:.1f}% variance)",
            xlabel="PC1", ylabel="PC2")
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=y_full.values,
                palette={0: "skyblue", 1: "salmon"}, s=40, alpha=0.7,
                ax=axes[1])
axes[1].set(title="True Disease Label in Same PCA Space",
            xlabel="PC1", ylabel="PC2")
plt.tight_layout()
plt.savefig("fig11_pca_clusters.png", dpi=150); plt.show()

# 7. Per-sample silhouette plot
sample_silhouettes = silhouette_samples(X, cluster_labels)
fig, ax = plt.subplots(figsize=(8, 5))
y_lower = 10
for i in range(K_OPTIMAL):
    s = np.sort(sample_silhouettes[cluster_labels == i])
    y_upper = y_lower + len(s)
    ax.fill_betweenx(np.arange(y_lower, y_upper), 0, s, alpha=0.7)
    ax.text(-0.05, y_lower + 0.5 * len(s), str(i))
    y_lower = y_upper + 10
ax.axvline(x=sil, color="red", linestyle="--",
           label=f"Mean Silhouette = {sil:.3f}")
ax.set(xlabel="Silhouette Coefficient", ylabel="Cluster",
       title="Silhouette Plot of Per-Sample Coefficients")
ax.legend(); plt.tight_layout()
plt.savefig("fig12_silhouette_plot.png", dpi=150); plt.show()

joblib.dump({"kmeans": kmeans, "labels": cluster_labels,
             "K": K_OPTIMAL, "silhouette": sil, "pca": pca},
            "kmeans_artifacts.joblib")
