import numpy as np
import pandas as pd

# ---- Configuration ----
CSV_PATH = "meteorite-landings.csv"
SAMPLE_SIZE = 700   # = None for the original 31.908 clean tuples
RANDOM_STATE = 42


def clean_meteorite_9_cols(csv_path: str):
    df = pd.read_csv(csv_path)

    # Delete geolocalization column
    df = df.drop(columns=["GeoLocation"]).copy()

    # Drop tuples with null values
    df = df.dropna().copy()
    
    # Filter fisical and temporal anomalies
    # Mass <= 0 or future years 
    df = df[(df["mass"] > 0) & (df["year"] >= 860) & (df["year"] <= 2026)]
    df = df[~((df["reclat"] == 0.0) & (df["reclong"] == 0.0))]
    df = df[df["reclat"].between(-90, 90) & df["reclong"].between(-180, 180)]

    # Optional stratified subsampling, especially reccomended for quantum simulation
    if SAMPLE_SIZE and len(df) > SAMPLE_SIZE:
        df_fell = df[df["fall"] == "Fell"]
        df_found = df[df["fall"] == "Found"]
        n_fell = min(len(df_fell), SAMPLE_SIZE // 3)
        n_found = SAMPLE_SIZE - n_fell
        df = pd.concat([
            df_fell.sample(n=n_fell, random_state=RANDOM_STATE),
            df_found.sample(n=n_found, random_state=RANDOM_STATE),
        ]).sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)

    # Change string columns to float to avoid errors (fall -> 'Found' -> 0, 'Fell' -> 1)
    df["fall"] = df["fall"].map({"Found": 0, "Fell": 1})

    # Recclass -> aggregate 6 mian classes + other to ensure >= 2 samples per class
    top_classes = df["recclass"].value_counts().nlargest(6).index
    df["recclass"] = pd.Categorical(
        np.where(df["recclass"].isin(top_classes), df["recclass"], "Other")
    ).codes

    #    - nametype: 'Valid' -> 1, 'Relict' -> 0
    df["nametype"] = (df["nametype"] == "Valid").astype(int)

    # Codofying by name lenght to mantain all columns as numbers
    df["name"] = df["name"].astype(str).str.len()

    # Reorganize columns
    #    0: fall | 1: mass | 2: recclass | 3..8: rest of features
    ordered_9_cols = [
        "fall",      # Index 0 -> Target Classification
        "mass",      # Index 1 -> Target Regresion
        "recclass",  # Index 2 -> Target Clustering
        "name",      # Index 3
        "id",        # Index 4
        "nametype",  # Index 5
        "year",      # Index 6
        "reclat",    # Index 7
        "reclong",   # Index 8
    ]
    df = df[ordered_9_cols].reset_index(drop=True)

    # Convert all features to python native types
    native_rows = []
    for row in df.itertuples(index=False):
        native_rows.append([
            int(row[0]), # fall (int nativo)
            float(row[1]), # mass (float nativo)
            int(row[2]), # recclass (int nativo)
            *[float(val) for val in row[3:]]  # 6 other features (float nativo)
        ])

    return native_rows, ordered_9_cols


# Execution and preparation 
if __name__ == "__main__":
    native_data, cols = clean_meteorite_9_cols(CSV_PATH)

    print(f"Total clean lines: {len(native_data)} | Columns ({len(cols)}): {cols}")
    print("Native types sample 0:", [type(x).__name__ for x in native_data[0]])
    print("Values tuple 0:", native_data[0])

    # Separate 6 features and each target in required position
    X = np.array([r[3:] for r in native_data], dtype=float)
    y_fall = np.array([r[0] for r in native_data], dtype=int)
    y_mass = np.log1p(np.array([r[1] for r in native_data], dtype=float))
    y_recclass = np.array([r[2] for r in native_data], dtype=int)

    # Matrixes ready for main functions
    data_for_class = np.column_stack([y_fall, X]) # target in index 0
    data_for_regr = np.column_stack([X[:, 0], y_mass, X[:, 1:]]) # target in index 1
    data_for_clust = np.column_stack([X[:, 0], X[:, 1], y_recclass, X[:, 2:]]) # target in index 2

    # data_class(data_for_class)
    # data_regr(data_for_regr)
    # data_clust(data_for_clust)