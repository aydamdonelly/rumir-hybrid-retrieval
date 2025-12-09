# Re-import libraries after code execution state reset
import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re

# Re-define base_path
base_path = "msmarco"

# Define a function that reads all JSON files in a directory and auto-detects t, d, dataset
def load_metrics_from_folder(folder):
    all_records = []

    for filename in os.listdir(folder):
        print("Test: ", filename)
        if not filename.endswith(".json"):
            continue
        match = re.match(r"([a-zA-Z]+)_t(\d+)_d(\d+)\.json", filename)
        if not match:
            continue
        dataset, t, d = match.groups()
        t, d = int(t), int(d)
        path = os.path.join(folder, filename)
        with open(path) as f:
            data = json.load(f)
            if dataset not in data["detailed_results"]:
                continue
            metrics = data["detailed_results"][dataset]["methods"]["semantic_enriched_score_fusion"]["metrics"]
            recall = float(metrics["Recall@100"])
            ndcg = float(metrics["NDCG@10"])
            all_records.append({
                "dataset": dataset,
                "t": t,
                "d": d,
                "Recall@100": recall,
                "NDCG@10": ndcg
            })
    return pd.DataFrame(all_records)

# Load from full directory
df_all = load_metrics_from_folder(base_path)

# Plot heatmaps per dataset
datasets = df_all["dataset"].unique()
fig, axs = plt.subplots(len(datasets), 2, figsize=(12, 5 * len(datasets)))

if len(datasets) == 1:
    axs = [axs]  # make it 2D-compatible

for i, dataset in enumerate(sorted(datasets)):
    df_subset = df_all[df_all["dataset"] == dataset]
    pivot_recall = df_subset.pivot(index="d", columns="t", values="Recall@100")
    pivot_ndcg = df_subset.pivot(index="d", columns="t", values="NDCG@10")

    sns.heatmap(pivot_recall, annot=True, fmt=".4f", cmap="Blues", ax=axs[i][0])
    axs[i][0].set_title(f"{dataset}: Recall@100")
    axs[i][0].set_xlabel("Tokens added (t)")
    axs[i][0].set_ylabel("Documents used (d)")

    sns.heatmap(pivot_ndcg, annot=True, fmt=".4f", cmap="Oranges", ax=axs[i][1])
    axs[i][1].set_title(f"{dataset}: NDCG@10")
    axs[i][1].set_xlabel("Tokens added (t)")
    axs[i][1].set_ylabel("Documents used (d)")

plt.tight_layout()
plt.show()
