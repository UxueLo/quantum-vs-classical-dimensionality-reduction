# Optuna configuration
N_TRIALS = 30  # number of trials (hyperparameter configurations tried) per model
OPTUNA_SEED = 42  # seed of the sampler: makes the search reproducible between runs
SAVE_OPTUNA_PLOTS = True  # To save the optimization history and parameter importance of every study as HTML

# Clustering configurations
CLUSTERING_OBJECTIVE = "silhouette"
MAX_CLUSTERS = 10  # maximum number of clusters to try
MAX_NOISE_FRACTION = 0.3  # max noise for DBSCAN to ignore