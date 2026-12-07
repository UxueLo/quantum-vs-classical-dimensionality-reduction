import os
import glob

import pandas as pd

# Builds the appendix tables from the CSV files saved by main.py in the "results" folder.
# For every task and every metric: one table with the models in rows and the reductions in columns,
# using the best configuration of each model (the same one chosen in the code).
# Everything is saved in results/appendix_tables.xlsx, one sheet per table, ready to copy.

FOLDER = "results"
REDUCTIONS = ["PCA", "KernelPCA", "UMAP", "QKPCA_ANGLE", "QKPCA_ZZ"]

# task: (column used to choose the best configuration, True if higher is better, metrics of the appendix)
TASKS = {
    "regression": ("cv_rmse", False, ["cv_rmse", "mae", "rmse", "r2"]),
    "classification": ("cv_accuracy", True, ["cv_accuracy", "accuracy", "error_rate", "sensitivity", "specificity",
                                             "g_mean", "precision", "recall", "f1", "f1_micro", "f1_weighted",
                                             "f0.5", "f2", "mcc", "roc_auc", "pr_auc"]),
    "clustering": ("train_silhouette", True, ["train_n_clusters", "train_noise_fraction", "train_silhouette",
                                              "train_calinski_harabasz", "train_davies_bouldin", "test_silhouette",
                                              "test_calinski_harabasz", "test_davies_bouldin", "test_ari",
                                              "test_ami", "test_homogeneity", "test_completeness"]),
}


# Best configuration of every model of one reduction (first one in case of a tie, like the code)
def best_configs(path, criterion, higher_is_better):
    df = pd.read_csv(path)
    df = df.dropna(subset=[criterion])
    idx = df.groupby("model", sort=False)[criterion].idxmax() if higher_is_better \
        else df.groupby("model", sort=False)[criterion].idxmin()
    return df.loc[idx].set_index("model")


def task_tables(task, criterion, higher_is_better, metrics):
    best = {}
    for reduction in REDUCTIONS:
        files = glob.glob(os.path.join(FOLDER, f"{task}_all_configs_{reduction}_n*.csv"))
        if files:
            best[reduction] = best_configs(files[0], criterion, higher_is_better)
    if not best:
        return {}

    models = list(dict.fromkeys(m for df in best.values() for m in df.index))
    tables = {}
    for metric in metrics:
        table = pd.DataFrame(index=models, columns=list(best.keys()), dtype=object)
        std_column = f"{metric}_std"
        for reduction, df in best.items():
            for model in df.index:
                value = df.loc[model, metric]
                # The CV metrics are written as mean ± standard deviation of the folds
                if std_column in df.columns:
                    value = f"{value:.3f} ± {df.loc[model, std_column]:.3f}"
                table.loc[model, reduction] = value
        table.index.name = "Model"
        tables[metric] = table

    # Best hyperparameters of every model and reduction
    hyper = pd.DataFrame(index=models, columns=list(best.keys()), dtype=object)
    for reduction, df in best.items():
        for model in df.index:
            hyper.loc[model, reduction] = df.loc[model, "hyperparameters"]
    hyper.index.name = "Model"
    tables["hyperparameters"] = hyper
    return tables


if __name__ == "__main__":
    output = os.path.join(FOLDER, "appendix_tables.xlsx")
    with pd.ExcelWriter(output) as writer:
        for task, (criterion, higher_is_better, metrics) in TASKS.items():
            tables = task_tables(task, criterion, higher_is_better, metrics)
            if not tables:
                print(f"{task}: no CSV files found, run main.py first")
                continue
            for name, table in tables.items():
                sheet = f"{task[:5]}_{name}"[:31]   # Excel sheet names have at most 31 characters
                table.to_excel(writer, sheet_name=sheet)
            print(f"{task}: {len(tables)} tables")
    print(f"Saved {output}")