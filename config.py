# Optuna configuration
N_TRIALS = 30  # number of trials (hyperparameter configurations tried) per model
OPTUNA_SEED = 42  # seed of the sampler: makes the search reproducible between runs
SAVE_OPTUNA_PLOTS = True  # To save the optimization history and parameter importance of every study as HTML

# Clustering configurations
CLUSTERING_OBJECTIVE = "silhouette"
MAX_CLUSTERS = 10  # maximum number of clusters to try
MAX_NOISE_FRACTION = 0.3  # max noise for DBSCAN to ignore

# Number of components after the reduction (the same for every reduction method)
# SEARCH_COMPONENTS = True: tries every number of N_COMPONENTS_LIST and recommends the best one for every task
# SEARCH_COMPONENTS = False: uses the fixed number of N_COMPONENTS (the one chosen with the search)
#
# Search done (N_TRIALS = 30, meteorites dataset with 6 features, so n = 2, 3, 4 and 5 were tried).
# Mean CV score of the best model of the 5 reduction methods, using only the train set:
#
#   task             metric                n=2    n=3    n=4    n=5
#   classification   cv_accuracy (higher)  0.918  0.928  0.934  0.934
#   regression       cv_rmse (lower)       2.100  2.083  2.085  2.080
#   clustering       silhouette (higher)   0.762  0.730  0.681  0.626
#
# Chosen n = 4 for every task:
#  - classification: n=4 ties with n=5, the smaller number of components is kept
#  - regression: n=3, 4 and 5 differ by less than 0.005 in RMSE (negligible), n=5 barely reduces (6 -> 5)
#  - clustering: the silhouette favours fewer dimensions and is inflated by DBSCAN ignoring its noise points,
#    so it is not comparable between numbers of components. The ARI does not get worse with n=4
SEARCH_COMPONENTS = False
N_COMPONENTS_LIST = list(range(2, 11))  # only the numbers smaller than the number of features are used
N_COMPONENTS = {"classification": 4, "regression": 4, "clustering": 4}