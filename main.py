import warnings
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.datasets import load_iris, load_diabetes, load_wine

from classification import data_class
from regression import data_regr
from clustering import data_clust
from reduction import reduce_all

if __name__ == "__main__":
    iris = load_iris()  # Test dataset
    data1 = np.column_stack([iris.target, iris.data])
    data_class(data1)

    diabetes = load_diabetes()
    data2 = np.column_stack([diabetes.data[:, 0], diabetes.target, diabetes.data[:, 1:]])
    data_regr(data2)

    wine = load_wine()
    data3 = np.column_stack([wine.data[:, 0], wine.data[:, 1], wine.target, wine.data[:, 2:]])
    data_clust(data3)