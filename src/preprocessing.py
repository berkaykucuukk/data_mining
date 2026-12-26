import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

RANDOM_STATE = 42

# Shared split of the whole project: "chronological" or "stratified"
SPLIT = "chronological"

def load_and_split_data(filepath="../data/weatherAUS.csv", test_size=0.20):
    """
    Loads the dataset, removes leakage/missing targets, creates row-wise
    engineered features, and performs the train/test split set in SPLIT.
    """
    df = pd.read_csv(filepath)

    # Drop leakage column if present
    if "RISK_MM" in df.columns:
        df = df.drop(columns=["RISK_MM"])

    # Drop rows with missing target
    df = df.dropna(subset=["RainTomorrow"]).copy()
    df["RainTomorrow"] = df["RainTomorrow"].map({"No": 0, "Yes": 1})

    # Clean invalid cloud values (9 = sky obscured, outside 0-8 okta scale)
    for col in ["Cloud9am", "Cloud3pm"]:
        if col in df.columns:
            df.loc[df[col] == 9, col] = np.nan

    # Chronological sorting
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Date", "Location"]).reset_index(drop=True)

    # Row-wise engineered features (safe before splitting)
    df["Month_sin"] = np.sin(2 * np.pi * df["Date"].dt.month / 12)
    df["Month_cos"] = np.cos(2 * np.pi * df["Date"].dt.month / 12)
    df["TempRange"] = df["MaxTemp"] - df["MinTemp"]
    df["TempChange"] = df["Temp3pm"] - df["Temp9am"]
    df["HumidityChange"] = df["Humidity3pm"] - df["Humidity9am"]
    df["PressureChange"] = df["Pressure3pm"] - df["Pressure9am"]
    df["LogRainfall"] = np.log1p(df["Rainfall"])
    df["LogEvaporation"] = np.log1p(df["Evaporation"])

    # Train / Test split (80% Train, 20% Test)
    if SPLIT == "chronological":
        split_idx = int(len(df) * (1 - test_size))
        cutoff = df["Date"].iloc[split_idx]  # keep each date entirely on one side
        train_df = df[df["Date"] < cutoff].copy()
        test_df = df[df["Date"] >= cutoff].copy()
    else:
        train_df, test_df = train_test_split(
            df, test_size=test_size, stratify=df["RainTomorrow"], random_state=RANDOM_STATE
        )

    drop_cols = ["RainTomorrow", "Date", "Rainfall", "Evaporation"]
    X_train = train_df.drop(columns=drop_cols)
    y_train = train_df["RainTomorrow"]

    X_test = test_df.drop(columns=drop_cols)
    y_test = test_df["RainTomorrow"]

    return X_train, X_test, y_train, y_test, train_df, test_df


def build_preprocessor(X):
    """
    Returns a leak-free ColumnTransformer for numeric and categorical features.
    """
    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols)
        ]
    )

    return preprocessor, numeric_cols, categorical_cols
