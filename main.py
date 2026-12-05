import warnings
warnings.filterwarnings("ignore")

import logging

import numpy as np
from sklearn.datasets import load_iris, load_diabetes, load_wine

from classification import data_class
from regression import data_regr
from clustering import data_clust
from reduction import reduce_all
from createCSV import run_pipeline

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    iris = load_iris()  # Test dataset
    data1 = np.column_stack([iris.target, iris.data])
    data_class(data1)

    diabetes = load_diabetes()
    data2 = np.column_stack([diabetes.data[:, 0], diabetes.target, diabetes.data[:, 1:]])
    data_regr(data2)

    wine = load_wine()
    data3 = np.column_stack([wine.data[:, 0], wine.data[:, 1], wine.target, wine.data[:, 2:]])
    data_clust(data3)

    # Paper meta-dataset: Gemini reads the PDFs in ./papers and extracts the variables,
    # then the math metrics are computed and everything is written to the CSV.
    try:
        run_pipeline(
            papers_dir = "papers",
            output_csv = "meta_dataset_quantum_advantage.csv",
            use_gemini = True,          # False -> reads papers/papers.json without calling the API
        )
    except RuntimeError as e:         # e.g. missing GEMINI_API_KEY or missing google-genai package
        print(f"\n[createCSV] Skipped: {e}")