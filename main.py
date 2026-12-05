import warnings
warnings.filterwarnings("ignore")

import logging

import numpy as np
from sklearn.datasets import load_iris, load_diabetes, load_wine

import warnings
warnings.filterwarnings("ignore")

import logging

import numpy as np

from classification import data_class
from regression import data_regr
from clustering import data_clust
from cleaning import clean_meteorite_9_cols, CSV_PATH

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # Meteorite Landings dataset (NASA), cleaned in cleaning.py
    native_data, cols = clean_meteorite_9_cols(CSV_PATH)

    # The 6 features and the target of every task, in the column each function expects
    X = np.array([r[3:] for r in native_data], dtype=float)
    y_fall = np.array([r[0] for r in native_data], dtype=int)
    y_mass = np.log1p(np.array([r[1] for r in native_data], dtype=float))
    y_recclass = np.array([r[2] for r in native_data], dtype=int)

    data_class(np.column_stack([y_fall, X]))                                # target in index 0
    data_regr(np.column_stack([X[:, 0], y_mass, X[:, 1:]]))                 # target in index 1
    data_clust(np.column_stack([X[:, 0], X[:, 1], y_recclass, X[:, 2:]]))   # target in index 2

    # Paper meta-dataset: Gemini reads the PDFs in ./papers and extracts the variables,
    # then the math metrics are computed and everything is written to the CSV.
    try:
        from createCSV import run_pipeline
        run_pipeline(
            papers_dir = "papers",
            output_csv = "meta_dataset_quantum_advantage.csv",
            use_gemini = True,          # False -> reads papers/papers.json without calling the API
        )
    except (ImportError, RuntimeError) as e:   # createCSV.py not found, missing GEMINI_API_KEY or google-genai
        print(f"\n[createCSV] Skipped: {e}")