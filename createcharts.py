import json
import matplotlib.pyplot as plt
import pandas as pd

# Load the placeholder JSON from file
with open("placeholder.json", "r") as f:
    results = json.load(f)

# Extract Recall@100 per dataset and method
plot_data = {}
for dataset, dataset_info in results["detailed_results"].items():
    method_data = dataset_info["methods"]
    recall_scores = {}
    for method_id, method_info in method_data.items():
        method_name = method_info["method_name"]
        recall = float(method_info["metrics"]["Recall@100"])
        print(f"Recall@100 for {method_name} on {dataset}: {recall}")
        recall_scores[method_name] = recall
    df = pd.DataFrame(list(recall_scores.items()), columns=["Method", "Recall@100"]).sort_values("Recall@100", ascending=False)
    plot_data[dataset] = df

# Plot a chart per dataset
figures = []
for dataset, df in plot_data.items():
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(df["Method"], df["Recall@100"])
    ax.set_title(f"Recall@100 - {dataset}")
    ax.set_xlabel("Recall@100")
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    plt.tight_layout()
    figures.append(fig)
