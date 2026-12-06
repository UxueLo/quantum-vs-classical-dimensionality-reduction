import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")   # save the figures as files without opening windows
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_score, recall_score,
                             f1_score, fbeta_score, matthews_corrcoef, roc_auc_score,
                             average_precision_score, roc_curve, precision_recall_curve)
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree
from utils import (run_optuna_search, save_csv, print_table, statistical_tests, suggest_max_depth,
                   best_components_summary, reduction_tests)
from config import N_TRIALS, SEARCH_COMPONENTS, N_COMPONENTS_LIST, N_COMPONENTS
from utils import (run_optuna_search, save_csv, print_table, statistical_tests, suggest_max_depth,
                   best_components_summary)
from reduction import reduce_all


# Function that computes all the evaluation metrics seen in class (03_c_Model_Evaluation)
def evaluation(y_test, y_pred, y_proba, classes):
    # Confusion matrix: row i = real class i, column j = predicted class j
    cm = confusion_matrix(y_test, y_pred, labels=classes)

    # TP, FP, FN and TN of every class (one class against the rest)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    tn = cm.sum() - (tp + fp + fn)

    # Sensitivity (TP/P) and specificity (TN/N). If a class doesn't appear in the test set
    # its value can't be computed (nan) and it is ignored in the average
    with np.errstate(divide="ignore", invalid="ignore"):
        if len(classes) == 2:
            # Binary problem: of the positive class (the second label)
            sensitivity = tp[1] / (tp[1] + fn[1])
            specificity = tn[1] / (tn[1] + fp[1])
        else:
            # Multiclass problem: of each class against the rest, then the macro average
            sensitivity = np.nanmean(tp / (tp + fn))
            specificity = np.nanmean(tn / (tn + fp))

    # ROC AUC and PR AUC need the probability of each class.
    # If the test set doesn't contain every class they can't be computed (nan)
    try:
        if len(classes) == 2:
            roc_auc = roc_auc_score(y_test, y_proba[:, 1])
            pr_auc = average_precision_score(y_test, y_proba[:, 1], pos_label=classes[1])
        else:
            roc_auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro", labels=classes)
            y_bin = label_binarize(y_test, classes=classes)
            pr_auc = average_precision_score(y_bin, y_proba, average="macro")
    except ValueError:
        roc_auc, pr_auc = np.nan, np.nan

    # Macro average: every class has the same weight (recommended in class when no class is more important).
    # The F1 is also given with the micro and weighted averages, to see how the averaging changes it
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "error_rate": 1 - accuracy_score(y_test, y_pred),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "g_mean": np.sqrt(sensitivity * specificity),
        "precision": precision_score(y_test, y_pred, labels=classes, average="macro", zero_division=0),
        "recall": recall_score(y_test, y_pred, labels=classes, average="macro", zero_division=0),
        "f1": f1_score(y_test, y_pred, labels=classes, average="macro", zero_division=0),
        "f1_micro": f1_score(y_test, y_pred, labels=classes, average="micro", zero_division=0),
        "f1_weighted": f1_score(y_test, y_pred, labels=classes, average="weighted", zero_division=0),
        "f0.5": fbeta_score(y_test, y_pred, beta=0.5, labels=classes, average="macro", zero_division=0),
        "f2": fbeta_score(y_test, y_pred, beta=2, labels=classes, average="macro", zero_division=0),
        "mcc": matthews_corrcoef(y_test, y_pred),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": cm.tolist(),
    }


# Scores used to compute ROC AUC, PR AUC and the curves. The predict_proba of the SVM is computed with an
# internal cross validation (Platt scaling) and sklearn warns it can be inconsistent with predict(): with some
# hyperparameters the probabilities are inverted (ROC AUC close to 0 with high accuracy). For models with a
# decision_function (the SVM) its scores are used instead, because they always agree with the predictions.
# They are converted to values between 0 and 1 that sum 1 per row (softmax), as roc_auc_score needs in multiclass
def ranking_scores(clf, X, y_proba):
    if not hasattr(clf, "decision_function"):
        return y_proba
    d = np.asarray(clf.decision_function(X), dtype=float)
    if d.ndim == 1:
        # Binary problem: one score per example, positive means the second class
        return np.column_stack([-d, d])
    e = np.exp(d - d.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


# Brier score: mean squared error between the predicted probabilities and the real class
# (0 = perfectly calibrated). Used to measure the probability calibration
def brier_score(y_test, y_proba, classes):
    y_onehot = (np.asarray(y_test).reshape(-1, 1) == np.asarray(classes).reshape(1, -1)).astype(float)
    return float(np.mean(np.sum((y_proba - y_onehot) ** 2, axis=1)))


# Function that calibrates the probabilities of a model (03_b_Probability_Calibration_Example):
# Platt scaling (sigmoid) and isotonic regression. Returns the Brier score before and after
def calibration(clf, X_train, y_train, X_test, y_test):
    result = {"brier_uncalibrated": round(brier_score(y_test, clf.predict_proba(X_test), clf.classes_), 3)}
    _, counts = np.unique(y_train, return_counts=True)
    n_splits = int(min(5, counts.min()))
    for method in ["sigmoid", "isotonic"]:
        if n_splits < 2:
            result[f"brier_{method}"] = None
            continue
        calibrated = CalibratedClassifierCV(clone(clf), method=method, cv=n_splits)
        calibrated.fit(X_train, y_train)
        result[f"brier_{method}"] = round(brier_score(y_test, calibrated.predict_proba(X_test),
                                                      calibrated.classes_), 3)
    return result


# Function that draws the ROC and Precision-Recall curves of the best configuration of every model.
# In multiclass problems the micro average curve (all the classes together) is drawn
def plot_curves(title, results, y_test, folder="results"):
    os.makedirs(folder, exist_ok=True)
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11, 4.5))
    for r in results:
        classes, y_proba = r["classes"], r["y_proba"]
        if len(classes) == 2:
            y_true = (np.asarray(y_test) == classes[1]).astype(int)
            scores = y_proba[:, 1]
        else:
            y_true = label_binarize(y_test, classes=classes).ravel()
            scores = y_proba.ravel()
        if len(np.unique(y_true)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true, scores)
        precision, recall, _ = precision_recall_curve(y_true, scores)
        ax_roc.plot(fpr, tpr, label=f"{r['model']} (AUC={r['test_metrics']['roc_auc']})")
        ax_pr.plot(recall, precision, label=f"{r['model']} (AUC={r['test_metrics']['pr_auc']})")
    ax_roc.plot([0, 1], [0, 1], "k--", label="Random guessing")
    ax_roc.set(title=f"ROC curve - {title}", xlabel="False positive rate", ylabel="True positive rate")
    ax_pr.set(title=f"Precision-Recall curve - {title}", xlabel="Recall", ylabel="Precision")
    ax_roc.legend(fontsize=8)
    ax_pr.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, f"curves_{title}.png"), dpi=120)
    plt.close(fig)


# Function that draws the best CART tree (03_b_CART notebook), useful to interpret the model
def plot_best_tree(title, clf, folder="results"):
    os.makedirs(folder, exist_ok=True)
    fig = plt.figure(figsize=(14, 7))
    plot_tree(clf, filled=True, max_depth=4, fontsize=7)
    plt.title(f"Best CART - {title}")
    fig.savefig(os.path.join(folder, f"tree_{title}.png"), dpi=120)
    plt.close(fig)


def classification(X_train, y_train, X_test, y_test, title="dataset"):
    # Stratified cross-validation (recommended 10-fold). If a class has less than 10 examples,
    # the number of folds is reduced to that number so every fold has every class
    _, counts = np.unique(y_train, return_counts=True)
    n_splits = int(min(10, counts.min()))
    if n_splits < 2:
        raise ValueError("Every class needs at least 2 examples in the train set")
    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)

    # Hyperparameter search space of each model. Instead of a fixed grid, Optuna (TPE sampler)
    # decides which configuration to try next, using the results of the previous trials

    # CART (Decision Tree)
    #  - splitting criterion: Gini index (CART) or entropy / information gain (ID3)
    #  - prepruning: max_depth and min_samples_leaf stop the tree construction early
    #  - postpruning: ccp_alpha is the cost complexity pruning of CART
    def space_cart(trial):
        criterion = trial.suggest_categorical("criterion", ["gini", "entropy"])
        max_depth = suggest_max_depth(trial, 2, 20)
        min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 20)
        ccp_alpha = trial.suggest_float("ccp_alpha", 0.0, 0.1)
        clf = DecisionTreeClassifier(criterion=criterion, max_depth=max_depth,
                                     min_samples_leaf=min_samples_leaf,
                                     ccp_alpha=ccp_alpha, random_state=42)
        hyperparameters = {"splitting_criterion": criterion,
                           "max_depth (prepruning)": max_depth,
                           "min_samples_leaf (prepruning)": min_samples_leaf,
                           "cost_complexity_alpha (postpruning)": round(ccp_alpha, 5)}
        return clf, hyperparameters

    # Gaussian Naive Bayes
    #  - var_smoothing: the small positive variance floor used when a feature
    #    has zero variance inside a class
    def space_naive_bayes(trial):
        var_smoothing = trial.suggest_float("var_smoothing", 1e-12, 1e-1, log=True)
        clf = GaussianNB(var_smoothing=var_smoothing)
        hyperparameters = {"variance_floor (var_smoothing)": var_smoothing}
        return clf, hyperparameters

    # Support Vector Machines (SVM)
    # We evaluate the admissible kernels seen in theory: linear, rbf, poly, sigmoid
    #  - C: regularization strength (log scale)
    #  - gamma: kernel coefficient (log scale). Not used by the linear kernel, so it is conditional
    #  - degree: degree of the polynomial, only for the poly kernel
    def space_svm(trial):
        kernel = trial.suggest_categorical("kernel", ["linear", "rbf", "poly", "sigmoid"])
        C_val = trial.suggest_float("C", 1e-2, 1e2, log=True)
        hyperparameters = {"kernel": kernel, "C": round(C_val, 5)}
        svc_params = {}
        if kernel != "linear":
            svc_params["gamma"] = trial.suggest_float("gamma", 1e-3, 1e1, log=True)
            hyperparameters["gamma"] = round(svc_params["gamma"], 5)
        if kernel == "poly":
            svc_params["degree"] = trial.suggest_int("degree", 2, 5)
            hyperparameters["degree"] = svc_params["degree"]
        # The probability=True parameter is mandatory to compute roc_auc and pr_auc in evaluation().
        # max_iter limits the iterations: with some data (e.g. the poly kernel) the SVM can take
        # forever to converge. The data is standardized because the SVM depends on the scale
        clf = make_pipeline(StandardScaler(),
                            SVC(kernel=kernel, C=C_val, probability=True, random_state=42,
                                max_iter=100000, **svc_params))
        return clf, hyperparameters

    # Random Forest
    # Ensemble method that creates multiple decision trees to reduce variance and overfitting
    #  - n_estimators: number of trees in the forest
    #  - max_features: feature randomness, number of features each tree can pick from ("sqrt", "log2" or all)
    #  - max_depth: prepruning of every tree
    def space_random_forest(trial):
        n_estimators = trial.suggest_int("n_estimators", 50, 300, step=50)
        max_depth = suggest_max_depth(trial, 2, 15)
        max_features = trial.suggest_categorical("max_features", ["sqrt", "log2", None])
        clf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                     max_features=max_features, random_state=42)
        hyperparameters = {"n_estimators": n_estimators, "max_depth": max_depth,
                           "max_features (feature randomness)": max_features}
        return clf, hyperparameters

    spaces = [("CART", space_cart),
              ("Gaussian Naive Bayes", space_naive_bayes),
              ("SVM", space_svm),
              ("Random Forest", space_random_forest)]

    # Optuna optimizes the mean accuracy of the cross validation, using only the train set
    def evaluate_trial(clf, hyperparameters):
        accs = cross_val_score(clf, X_train, y_train, cv=kf)
        cv_acc = sum(accs) / len(accs)

        start = time.perf_counter()
        clf = clf.fit(X_train, y_train)
        train_time = time.perf_counter() - start
        y_pred = clf.predict(X_test)
        y_proba = ranking_scores(clf, X_test, clf.predict_proba(X_test))
        metrics = evaluation(y_test, y_pred, y_proba, clf.classes_)

        result = {"hyperparameters": hyperparameters,
                  "cv_accuracy": round(float(cv_acc), 3),
                  "cv_accuracy_std": round(float(np.std(accs)), 3),
                  "train_time_s": round(train_time, 4),
                  "cv_scores": accs,
                  "test_metrics": {k: (round(float(v), 3) if k != "confusion_matrix" else v)
                                   for k, v in metrics.items()},
                  "clf": clf, "y_proba": y_proba, "classes": clf.classes_}
        return float(cv_acc), result

    results = []
    for name, space in spaces:
        results += run_optuna_search(name, space, evaluate_trial, direction="maximize",
                                     n_trials=N_TRIALS, study_name=f"classification_{title}_{name}")

    # Table with every configuration tried (one row per Optuna trial), saved as a CSV in the "results" folder
    save_csv([{"model": r["model"], "hyperparameters": r["hyperparameters"], "cv_accuracy": r["cv_accuracy"],
               "cv_accuracy_std": r["cv_accuracy_std"], "train_time_s": r["train_time_s"], **r["test_metrics"]}
              for r in results],
             ["model", "hyperparameters", "cv_accuracy", "cv_accuracy_std", "train_time_s", "accuracy",
              "error_rate", "sensitivity", "specificity", "g_mean", "precision", "recall", "f1", "f1_micro",
              "f1_weighted", "f0.5", "f2", "mcc", "roc_auc", "pr_auc"],
             f"classification_all_configs_{title}.csv")

    # Best hyperparameter configuration of each model according to the cross validation
    best = {}
    for r in results:
        if r["model"] not in best or r["cv_accuracy"] > best[r["model"]]["cv_accuracy"]:
            best[r["model"]] = r

    for r in best.values():
        r["calibration"] = calibration(r["clf"], X_train, y_train, X_test, y_test)

    plot_curves(title, list(best.values()), y_test)
    plot_best_tree(title, best["CART"]["clf"])

    return list(best.values())


def data_class(df):
    print("\n" + "=" * 40 + " CLASSIFICATION " + "=" * 40)
    # For every dataset the classification target feature will be index = 0
    y = df[:, 0]
    X = df[:, 1:].astype(float)

    # Stratified split: train and test keep the same class proportions (recommended in class).
    # It can't be used if a class has only 1 example
    _, counts = np.unique(y, return_counts=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if counts.min() >= 2 else None
    )

    # Every reduction method depends on the scale of the features, so they are standardized before the
    # reduction (mean 0 and standard deviation 1). The scaler is fit only on train
    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

    # Search: every number of components of N_COMPONENTS_LIST. Final run: the fixed number of config.py
    n_values = N_COMPONENTS_LIST if SEARCH_COMPONENTS else [N_COMPONENTS["classification"]]
    reduced = reduce_all(X_train, y_train, X_test, y_test, n_values)

    metric_names = ["accuracy", "error_rate", "sensitivity", "specificity", "g_mean", "precision",
                    "recall", "f1", "f1_micro", "f1_weighted", "f0.5", "f2", "mcc", "roc_auc", "pr_auc"]

    summary = []
    for name, (Xtr, ytr, Xte, yte) in reduced.items():
        print(f"\n########## {name} ##########")
        results = classification(Xtr, ytr, Xte, yte, title=name)

        # Best model of this reduction and number of components (highest CV accuracy), for the final summary
        best = max(results, key=lambda r: r["cv_accuracy"])
        method, n = name.rsplit("_n", 1)
        summary.append({"method": method, "n": int(n), "model": best["model"], "score": best["cv_accuracy"],
         "cv_scores": best["cv_scores"]})
        # Table: best configuration of every model and the value of every metric on the test set
        rows = []
        for r in results:
            row = {"model": r["model"], "cv_accuracy": r["cv_accuracy"]}
            row.update({m: r["test_metrics"][m] for m in metric_names})
            rows.append(row)
        print_table(rows, ["model", "cv_accuracy"] + metric_names)

        # Statistical tests: are the differences between the models of this reduction significant?
        result = statistical_tests({r["model"]: r["cv_scores"] for r in results})
        print(f"\nStatistical tests between models: {result['conclusion']}"
              + (f" -> {', '.join(result['different_pairs'])}" if result.get("different_pairs") else ""))

        # Probability calibration (Brier score, lower is better) and training time
        print("\nCalibration (Brier score) and training time:")
        cal_rows = [{"model": r["model"], **r["calibration"], "train_time_s": r["train_time_s"]}
                    for r in results]
        print_table(cal_rows, ["model", "brier_uncalibrated", "brier_sigmoid", "brier_isotonic", "train_time_s"])

        print("\nBest hyperparameters (Optuna) and confusion matrix:")
        for r in results:
            print(f"   {r['model']}: {r['hyperparameters']}  confusion_matrix={r['test_metrics']['confusion_matrix']}")

    best_components_summary(summary, "cv_accuracy", True, "classification")
    reduction_tests(summary, "cv_accuracy", "classification")