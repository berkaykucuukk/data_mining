import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

RANDOM_STATE = 42

def load_and_split_data(filepath="../data/weatherAUS.csv", test_size=0.20):
    """
    Veriyi yükler, leakage sütununu (RISK_MM) ve hedefi eksik satırları temizler,
    kronolojik olarak train ve test setlerine ayırır.
    """
    df = pd.read_csv(filepath)

    # Leakage sütunu varsa sil
    if "RISK_MM" in df.columns:
        df = df.drop(columns=["RISK_MM"])

    # Hedef değişkeni (RainTomorrow) eksik olan satırları at
    df = df.dropna(subset=["RainTomorrow"]).copy()
    df["RainTomorrow"] = df["RainTomorrow"].map({"No": 0, "Yes": 1})

    # Kronolojik sıralama ve Month (mevsimsellik) özelliği
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    df["Month"] = df["Date"].dt.month.astype(str)  # Kategorik olarak işlensin

    # Kronolojik Train / Test ayrımı (%80 Train, %20 Test)
    split_idx = int(len(df) * (1 - test_size))
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    X_train = train_df.drop(columns=["RainTomorrow", "Date"])
    y_train = train_df["RainTomorrow"]

    X_test = test_df.drop(columns=["RainTomorrow", "Date"])
    y_test = test_df["RainTomorrow"]

    return X_train, X_test, y_train, y_test, train_df, test_df


def build_preprocessor(X):
    """
    Sayısal ve kategorik sütunlar için Pipeline içinde çalışacak
    sızıntısız (leak-free) ön işleme adımlarını döndürür.
    """
    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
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
