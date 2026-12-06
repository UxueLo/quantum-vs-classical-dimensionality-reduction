import os
import csv
import warnings

import numpy as np
import optuna  # Automatic hyperparameter optimization
from scipy.stats import f_oneway, tukey_hsd, kruskal, shapiro, levene

from config import OPTUNA_SEED, SAVE_OPTUNA_PLOTS

optuna.logging.set_verbosity(optuna.logging.WARNING)  # one line per trial would flood the console
from utils import (run_optuna_search, save_csv, print_table, statistical_tests, suggest_max_depth,
                   best_components_summary, reduction_tests)

def save_csv(rows, columns, filename, folder="results"):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, filename), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def print_table(rows, columns):
    widths = [max(len(str(c)), *(len(str(r.get(c, ""))) for r in rows)) for c in columns]
    print("  ".join(str(c).ljust(w) for c, w in zip(columns, widths)))
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print("  ".join(str(r.get(c, "")).ljust(w) for c, w in zip(columns, widths)))


# Function that shows, for every reduction method, the CV score of its best model with every number of components.
# With more than one number of components it also recommends the fixed one: the number with the best mean
# score over all the reduction methods (only train data is used, the test set is not touched)
# summary = [{"method", "n", "model", "score"}]
def best_components_summary(summary, metric, higher_is_better, task):
    methods = list(dict.fromkeys(s["method"] for s in summary))
    n_values = sorted({s["n"] for s in summary})
    rows = []
    for method in methods:
        entries = [s for s in summary if s["method"] == method]
        best = max(entries, key=lambda s: s["score"] if higher_is_better else -s["score"])
        row = {"method": method}
        row.update({f"n={s['n']}": s["score"] for s in entries})
        row.update({"best_n": best["n"], "best_model": best["model"], f"best_{metric}": best["score"]})
        rows.append(row)

    recommended = None
    if len(n_values) > 1:
        means = {n: float(np.mean([s["score"] for s in summary if s["n"] == n])) for n in n_values}
        recommended = max(means, key=means.get) if higher_is_better else min(means, key=means.get)
        mean_row = {"method": "MEAN", "best_n": recommended, f"best_{metric}": round(means[recommended], 3)}
        mean_row.update({f"n={n}": round(m, 3) for n, m in means.items()})
        rows.append(mean_row)

    columns = ["method"] + [f"n={n}" for n in n_values] + ["best_n", "best_model", f"best_{metric}"]
    print(f"\nScore of the best model of every reduction method and number of components ({metric}):")
    print_table(rows, columns)
    save_csv(rows, columns, f"{task}_best_components.csv")
    if recommended is not None:
        print(f"Recommended fixed number of components for {task}: {recommended} "
              f"(best mean {metric} over all the reduction methods)")

# Function that checks if the differences between the reduction methods are statistically significant.
# For every reduction method it uses the CV scores of its best model (every method uses the same folds)
# summary = [{"method", "n", "model", "score", "cv_scores"}]
def reduction_tests(summary, metric, task):
    rows = [{"method": f"{s['method']}_n{s['n']}", "best_model": s["model"],
             f"mean_{metric}": round(float(np.mean(s["cv_scores"])), 3),
             f"std_{metric}": round(float(np.std(s["cv_scores"])), 3)} for s in summary]
    columns = ["method", "best_model", f"mean_{metric}", f"std_{metric}"]
    print(f"\n{metric} of the best model of every reduction method (mean and standard deviation of the folds):")
    print_table(rows, columns)
    save_csv(rows, columns, f"{task}_reduction_tests.csv")

    result = statistical_tests({f"{s['method']}_n{s['n']}": s["cv_scores"] for s in summary})
    test = f" ({result['test']}, p={result['p_value']})" if result.get("test") else ""
    print(f"Statistical tests between reduction methods{test}: {result['conclusion']}"
          + (f" -> {', '.join(result['different_pairs'])}" if result.get("different_pairs") else ""))

# Conditional search space for the maxi depth of a tree
# Optuna decides if the depth is limited at all (None = unlimited) and, only in that case, which depth to use
def suggest_max_depth(trial, low=2, high=20):
    if trial.suggest_categorical("limit_depth", [True, False]):
        return trial.suggest_int("max_depth", low, high)
    return None


def save_optuna_plots(study, name, folder="results"):
    try:
        import optuna.visualization as vis
    except ImportError:
        return
    os.makedirs(folder, exist_ok=True)
    safe_name = name.replace(" ", "_")
    for plot_name, plot_function in [("history", vis.plot_optimization_history),
                                     ("importance", vis.plot_param_importances)]:
        try:
            plot_function(study).write_html(os.path.join(folder, f"optuna_{plot_name}_{safe_name}.html"))
        except Exception:
            # plotly not installed, or not enough trials / parameters to compute the plot
            pass


# Function that optimizes the hyperparameters of ONE model with Optuna and returns the result of every completed trial
def run_optuna_search(model_name, space, evaluate_trial, direction, n_trials, study_name):
    results = []

    def objective(trial):
        model, hyperparameters = space(trial)
        score, result = evaluate_trial(model, hyperparameters)
        result["model"] = model_name
        results.append(result)
        return score

    study = optuna.create_study(direction=direction, study_name=study_name,
                                sampler=optuna.samplers.TPESampler(seed=OPTUNA_SEED))
    study.optimize(objective, n_trials=n_trials)

    if SAVE_OPTUNA_PLOTS and results:
        save_optuna_plots(study, study_name)
    return results


# Function that checks if the differences between several groups of cross validation scores are
# statistically significant (03_c_Model_Evaluation): ANOVA + Tukey's HSD, or Kruskal-Wallis if the
# ANOVA assumptions (normality and homogeneity of variances) are not met.
# groups = {name: [score of every fold]}
def statistical_tests(groups, alpha=0.05):
    names = list(groups.keys())
    values = [np.asarray(groups[n], dtype=float) for n in names]

    if len(values) < 2:
        return {"test": None, "conclusion": "At least 2 groups are needed"}

    # If every fold of every group has the same score, there is nothing to test
    if np.allclose(np.concatenate(values), values[0][0]):
        return {"test": None, "conclusion": "All the groups have exactly the same scores"}

    # ANOVA assumptions: normality (Shapiro-Wilk) and homogeneity of variances (Levene)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        normal = all(np.ptp(v) > 0 and shapiro(v).pvalue > alpha for v in values)
        equal_var = levene(*values).pvalue > alpha

    if normal and equal_var:
        test, p_value = "ANOVA", f_oneway(*values).pvalue
    else:
        # Non-parametric alternative seen in class
        test, p_value = "Kruskal-Wallis", kruskal(*values).pvalue

    result = {"test": test, "p_value": round(float(p_value), 4)}
    if p_value < alpha:
        result["conclusion"] = "At least one group is significantly different"
        # Post-hoc test seen in class: which specific pairs are different
        tukey = tukey_hsd(*values)
        result["different_pairs"] = [f"{names[i]} vs {names[j]} (p={tukey.pvalue[i, j]:.4f})"
                                     for i in range(len(names)) for j in range(i + 1, len(names))
                                     if tukey.pvalue[i, j] < alpha]
    else:
        result["conclusion"] = "No significant differences"
    return result