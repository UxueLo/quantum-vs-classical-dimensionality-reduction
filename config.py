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
SEARCH_COMPONENTS = True
N_COMPONENTS_LIST = list(range(2, 11))  # only the numbers smaller than the number of features are used
N_COMPONENTS = {"classification": 4, "regression": 4, "clustering": 4}