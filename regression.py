import numpy as np
import optuna
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, RationalQuadratic
from sklearn.linear_model import (LinearRegression, Ridge, Lasso, ElasticNet, SGDRegressor,
                                  RANSACRegressor, TheilSenRegressor, HuberRegressor,
                                  QuantileRegressor)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from config import N_TRIALS, SEARCH_COMPONENTS, N_COMPONENTS_LIST, N_COMPONENTS
from utils import (run_optuna_search, save_csv, print_table, statistical_tests, suggest_max_depth,
                   best_components_summary, reduction_tests)
from reduction import reduce_all


# Function that computes the regression metrics used in the paper (04_a_regression, "Evaluating Regression Models")
# MSE (same ranking as RMSE), adjusted R2 (same ranking as R2 with a fixed number of components),
# MAPE (unstable with targets close to 0) and MSLE (the target already has a logarithm) are not used
def evaluation_regression(y_test, y_pred):
    y_test = np.asarray(y_test, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "mae": mean_absolute_error(y_test, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
        "r2": r2_score(y_test, y_pred) if len(y_test) > 1 else np.nan,
    }


def regression(X_train, y_train, X_test, y_test, title="dataset"):
    y_train = np.asarray(y_train, dtype=float)
    y_test = np.asarray(y_test, dtype=float)

    # 10-fold cross validation (in regression there are no classes, so it can't be stratified)
    n_splits = int(min(10, len(y_train)))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=0)
    # Smallest train set inside a fold (KNN can't use more neighbors than that)
    min_fold_train = len(y_train) - int(np.ceil(len(y_train) / n_splits))

    # MAD of the target, used to give RANSAC thresholds that adapt to any dataset
    mad = np.median(np.abs(y_train - np.median(y_train)))

    # Some models need the features (and the target) to have a similar scale
    def scaled(model):
        return TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), model),
                                          transformer=StandardScaler())

    # Ordinary Least Squares (OLS): no hyperparameters (a single trial is enough)
    def space_ols(trial):
        return LinearRegression(), {}

    # Ridge regression (L2 regularization). alpha = strength of the regularization
    def space_ridge(trial):
        alpha = trial.suggest_float("alpha", 1e-3, 1e3, log=True)
        return scaled(Ridge(alpha=alpha)), {"alpha (L2 regularization)": round(alpha, 5)}

    # Lasso regression (L1 regularization, sets some coefficients to zero)
    def space_lasso(trial):
        alpha = trial.suggest_float("alpha", 1e-4, 1e1, log=True)
        return scaled(Lasso(alpha=alpha, max_iter=10000)), {"alpha (L1 regularization)": round(alpha, 5)}

    # Elastic Net: mix of Ridge and Lasso. l1_ratio = proportion of L1
    def space_elastic_net(trial):
        alpha = trial.suggest_float("alpha", 1e-4, 1e1, log=True)
        l1_ratio = trial.suggest_float("l1_ratio", 0.05, 0.95)
        return (scaled(ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=10000)),
                {"alpha": round(alpha, 5), "l1_ratio": round(l1_ratio, 3)})

    # Stochastic Gradient Descent (SGD) regression. l1_ratio only exists with the elasticnet penalty
    def space_sgd(trial):
        penalty = trial.suggest_categorical("penalty", ["l2", "l1", "elasticnet"])
        alpha = trial.suggest_float("alpha", 1e-5, 1e-1, log=True)
        sgd_params = {}
        hyperparameters = {"penalty": penalty, "alpha": round(alpha, 6)}
        if penalty == "elasticnet":
            sgd_params["l1_ratio"] = trial.suggest_float("l1_ratio", 0.05, 0.95)
            hyperparameters["l1_ratio"] = round(sgd_params["l1_ratio"], 3)
        model = scaled(SGDRegressor(penalty=penalty, alpha=alpha, max_iter=5000, random_state=42,
                                    **sgd_params))
        return model, hyperparameters

    # Polynomial regression: Polynomial Features + a linear regression (04_b notebook).
    # degree = degree of the polynomial (usually not greater than 3 or 4, to avoid overfitting)
    def space_polynomial(trial):
        degree = trial.suggest_int("degree", 2, 4)
        linear_model = trial.suggest_categorical("linear_model", ["OLS", "Ridge"])
        if linear_model == "Ridge":
            alpha = trial.suggest_float("ridge_alpha", 1e-2, 1e2, log=True)
            linear, label = Ridge(alpha=alpha), f"Ridge(alpha={alpha:.4g})"
        else:
            linear, label = LinearRegression(), "OLS"
        model = make_pipeline(PolynomialFeatures(degree=degree), StandardScaler(), linear)
        return model, {"degree": degree, "linear_model": label}

    # Robust regression 1: RANSAC combined with OLS (04_c notebook)
    #  - max_trials: number of iterations
    #  - min_samples: minimum proportion of randomly chosen training examples
    #  - residual_threshold: max distance to the line to be an inlier (None = MAD, the default)
    def space_ransac(trial):
        max_trials = trial.suggest_int("max_trials", 50, 300, step=50)
        min_samples = trial.suggest_float("min_samples", 0.3, 0.99)
        if trial.suggest_categorical("default_threshold", [True, False]) or mad == 0:
            threshold, threshold_label = None, "MAD (default)"
        else:
            threshold_factor = trial.suggest_float("threshold_factor", 0.1, 5.0, log=True)
            threshold, threshold_label = threshold_factor * mad, f"{threshold_factor:.3g} x MAD"
        model = RANSACRegressor(LinearRegression(), max_trials=max_trials, min_samples=min_samples,
                                residual_threshold=threshold, random_state=42)
        return model, {"max_trials": max_trials, "min_samples": round(min_samples, 3),
                       "residual_threshold": threshold_label}

    # Robust regression 2: Theil-Sen. max_subpopulation limits the combinations (and the runtime)
    def space_theil_sen(trial):
        max_subpopulation = trial.suggest_int("max_subpopulation", 500, 10000, log=True)
        return (TheilSenRegressor(max_subpopulation=max_subpopulation, random_state=42),
                {"max_subpopulation": max_subpopulation})

    # Robust regression 3: Huber. epsilon = threshold where the loss changes from MSE to MAE
    # (1.35 is the value recommended in class: 95% efficiency with normal errors). It must be > 1
    def space_huber(trial):
        epsilon = trial.suggest_float("epsilon", 1.1, 3.0)
        alpha = trial.suggest_float("alpha", 1e-5, 1e-1, log=True)
        return (HuberRegressor(epsilon=epsilon, alpha=alpha, max_iter=1000),
                {"epsilon": round(epsilon, 3), "alpha (L2 regularization)": round(alpha, 6)})

    # Additional regression methods in sklearn seen in class
    # Decision Tree regression (prepruning with max_depth and min_samples_leaf)
    def space_decision_tree(trial):
        max_depth = suggest_max_depth(trial, 2, 20)
        min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 30)
        model = DecisionTreeRegressor(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                      random_state=42)
        return model, {"max_depth (prepruning)": max_depth,
                       "min_samples_leaf (prepruning)": min_samples_leaf}

    def space_random_forest(trial):
        n_estimators = trial.suggest_int("n_estimators", 50, 200, step=50)
        max_depth = suggest_max_depth(trial, 2, 15)
        model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth,
                                      random_state=42)
        return model, {"n_estimators": n_estimators, "max_depth": max_depth}

    # Support Vector Regression (SVR). gamma is not used by the linear kernel, degree only by poly
    def space_svr(trial):
        kernel = trial.suggest_categorical("kernel", ["linear", "rbf", "poly"])
        C_val = trial.suggest_float("C", 1e-2, 1e2, log=True)
        epsilon = trial.suggest_float("epsilon", 1e-3, 1.0, log=True)
        hyperparameters = {"kernel": kernel, "C": round(C_val, 5), "epsilon": round(epsilon, 5)}
        svr_params = {}
        if kernel != "linear":
            svr_params["gamma"] = trial.suggest_float("gamma", 1e-3, 1e1, log=True)
            hyperparameters["gamma"] = round(svr_params["gamma"], 5)
        if kernel == "poly":
            svr_params["degree"] = trial.suggest_int("degree", 2, 4)
            hyperparameters["degree"] = svr_params["degree"]
        return scaled(SVR(kernel=kernel, C=C_val, epsilon=epsilon, **svr_params)), hyperparameters

    # Nearest neighbor regression (KNN). It can't use more neighbors than the smallest train fold
    def space_knn(trial):
        n_neighbors = trial.suggest_int("n_neighbors", 1, max(1, min(30, min_fold_train)))
        weights = trial.suggest_categorical("weights", ["uniform", "distance"])
        model = scaled(KNeighborsRegressor(n_neighbors=n_neighbors, weights=weights))
        return model, {"n_neighbors": n_neighbors, "weights": weights}

    # Quantile regression: predicts a quantile of the target instead of the mean (more robust to outliers)
    #  - quantile: which quantile is predicted (0.5 = the median)
    #  - alpha: L1 regularization
    def space_quantile(trial):
        quantile = trial.suggest_float("quantile", 0.25, 0.75)
        alpha = trial.suggest_float("alpha", 1e-5, 1.0, log=True)
        model = scaled(QuantileRegressor(quantile=quantile, alpha=alpha, solver="highs"))
        return model, {"quantile": round(quantile, 3), "alpha (L1 regularization)": round(alpha, 6)}

    # Gaussian Process regression
    #  - kernel: covariance function (similarity between examples). Its length scale is fitted automatically
    #  - alpha: noise added to the diagonal (regularization)
    def space_gaussian_process(trial):
        kernel_name = trial.suggest_categorical("kernel", ["RBF", "Matern 1.5", "Matern 2.5", "RationalQuadratic"])
        kernels = {"RBF": RBF(), "Matern 1.5": Matern(nu=1.5), "Matern 2.5": Matern(nu=2.5),
                   "RationalQuadratic": RationalQuadratic()}
        alpha = trial.suggest_float("alpha", 1e-3, 1.0, log=True)
        model = scaled(GaussianProcessRegressor(kernel=kernels[kernel_name], alpha=alpha, random_state=42))
        return model, {"kernel": kernel_name, "alpha (noise)": round(alpha, 5)}

    # (model name, search space, number of trials)
    spaces = [("OLS", space_ols, 1),
              ("Ridge", space_ridge, N_TRIALS),
              ("Lasso", space_lasso, N_TRIALS),
              ("Elastic Net", space_elastic_net, N_TRIALS),
              ("SGD", space_sgd, N_TRIALS),
              ("Polynomial Regression", space_polynomial, N_TRIALS),
              ("RANSAC", space_ransac, N_TRIALS),
              ("Theil-Sen", space_theil_sen, N_TRIALS),
              ("Huber", space_huber, N_TRIALS),
              ("Decision Tree", space_decision_tree, N_TRIALS),
              ("Random Forest", space_random_forest, N_TRIALS),
              ("SVR", space_svr, N_TRIALS),
              ("KNN", space_knn, N_TRIALS),
              ("Quantile Regression", space_quantile, N_TRIALS),
              ("Gaussian Process", space_gaussian_process, N_TRIALS)]

    # Optuna optimizes the mean RMSE of the cross validation using only the train set
    def evaluate_trial(model, hyperparameters):
        # If a configuration fails in some fold (ex. RANSAC can't find inliers) the trial is pruned
        scores = cross_val_score(model, X_train, y_train, cv=kf,
                                 scoring="neg_root_mean_squared_error", error_score=np.nan)
        rmses = -scores
        if np.any(np.isnan(rmses)):
            raise optuna.TrialPruned()

        try:
            model = model.fit(X_train, y_train)
        except ValueError:
            raise optuna.TrialPruned()
        y_pred = model.predict(X_test)
        metrics = evaluation_regression(y_test, y_pred)

        result = {"hyperparameters": hyperparameters,
                  "cv_rmse": round(float(np.mean(rmses)), 3),
                  "cv_rmse_std": round(float(np.std(rmses)), 3),
                  "cv_scores": rmses,
                  "test_metrics": {k: round(float(v), 3) for k, v in metrics.items()}}
        return float(np.mean(rmses)), result

    results = []
    for name, space, n_trials in spaces:
        results += run_optuna_search(name, space, evaluate_trial, direction="minimize",
                                     n_trials=n_trials, study_name=f"regression_{title}_{name}")

    # Table with every configuration tried (04_g notebook, one row per Optuna trial),
    # saved as a CSV in the "results" folder
    save_csv([{"model": r["model"], "hyperparameters": r["hyperparameters"], "cv_rmse": r["cv_rmse"],
               "cv_rmse_std": r["cv_rmse_std"], **r["test_metrics"]} for r in results],
             ["model", "hyperparameters", "cv_rmse", "cv_rmse_std", "mae", "rmse", "r2"],
             f"regression_all_configs_{title}.csv")

    # Best hyperparameter configuration of each model according to the cross validation
    # (in regression the best one is the one with the LOWEST error)
    best = {}
    for r in results:
        if r["model"] not in best or r["cv_rmse"] < best[r["model"]]["cv_rmse"]:
            best[r["model"]] = r

    return list(best.values())


def data_regr(df):
    print("\n" + "=" * 40 + " REGRESSION " + "=" * 40)
    # For every dataset the regression target feature will be index = 1
    y = df[:, 1]
    X = np.delete(df, 1, axis=1)   # every column except column 1

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Every reduction method depends on the scale of the features, so they are standardized before the
    # reduction (mean 0 and standard deviation 1). The scaler is fit only on train
    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

    # Search: every number of components of N_COMPONENTS_LIST. Final run: the fixed number of config.py
    n_values = N_COMPONENTS_LIST if SEARCH_COMPONENTS else [N_COMPONENTS["regression"]]
    reduced = reduce_all(X_train, y_train, X_test, y_test, n_values)

    metric_names = ["mae", "rmse", "r2"]

    summary = []
    for name, (Xtr, ytr, Xte, yte) in reduced.items():
        print(f"\n########## {name} ##########")
        results = regression(Xtr, ytr, Xte, yte, title=name)

        # Best model of this reduction and number of components (lowest CV error), for the final summary
        best = min(results, key=lambda r: r["cv_rmse"])
        method, n = name.rsplit("_n", 1)
        summary.append({"method": method, "n": int(n), "model": best["model"], "score": best["cv_rmse"],
        "cv_scores": best["cv_scores"]})

        # Table: best configuration of every model and the value of every metric on the test set
        rows = []
        for r in results:
            row = {"model": r["model"], "cv_rmse": r["cv_rmse"]}
            row.update({m: r["test_metrics"][m] for m in metric_names})
            rows.append(row)
        print_table(rows, ["model", "cv_rmse"] + metric_names)

        # Statistical tests: are the differences between the models of this reduction significant?
        result = statistical_tests({r["model"]: r["cv_scores"] for r in results})
        print(f"\nStatistical tests between models: {result['conclusion']}"
              + (f" -> {', '.join(result['different_pairs'])}" if result.get("different_pairs") else ""))

        print("\nBest hyperparameters (Optuna):")
        for r in results:
            print(f"   {r['model']}: {r['hyperparameters']}")

    best_components_summary(summary, "cv_rmse", False, "regression")
    reduction_tests(summary, "cv_rmse", "regression")