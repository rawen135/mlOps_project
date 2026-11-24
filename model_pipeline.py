"""Pipeline de segmentation (Adult / K-Means) modularisé à partir du notebook AML."""

import numpy as np
import pandas as pd
import joblib
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

RANDOM_STATE = 42
COLS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    "income",
]
CAT_MISSING = ["workclass", "occupation", "native-country"]
FEATURES = [
    "age",
    "education-num",
    "hours-per-week",
    "capital_gain_log",
    "capital_loss_log",
    "capital_net_log",
    "married",
    "sex_enc",
]


def _iqr_bounds(s):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def prepare_data(path="adult.data"):
    """Charge adult.data, nettoie, crée les variables et standardise.

    Args:
        path (str): chemin du fichier adult.data (sans en-tête).
    Returns:
        tuple: (df nettoyé avec variables créées, X standardisé (DataFrame), scaler ajusté)
    """
    df = pd.read_csv(path, names=COLS, skipinitialspace=True)
    df = df.drop_duplicates().reset_index(drop=True)
    df = df.replace("?", np.nan)
    df[CAT_MISSING] = SimpleImputer(strategy="most_frequent").fit_transform(
        df[CAT_MISSING]
    )

    for c in ["age", "hours-per-week"]:  # plafonnement IQR
        lo, hi = _iqr_bounds(df[c])
        df[c] = df[c].clip(lower=lo, upper=hi)

    df["capital_gain_log"] = np.log1p(df["capital-gain"])
    df["capital_loss_log"] = np.log1p(df["capital-loss"])
    df["capital_net"] = df["capital-gain"] - df["capital-loss"]
    df["capital_net_log"] = np.sign(df["capital_net"]) * np.log1p(
        df["capital_net"].abs()
    )
    df["married"] = df["marital-status"].str.startswith("Married").astype(int)
    df["sex_enc"] = df["sex"].map({"Female": 0, "Male": 1})

    scaler = StandardScaler()
    X = pd.DataFrame(
        scaler.fit_transform(df[FEATURES]), columns=FEATURES, index=df.index
    )
    return df, X, scaler


def train_model(X, k=4):
    """Entraîne un K-Means à k clusters et renvoie le modèle."""
    if k < 2:
        raise ValueError("k doit être >= 2")
    return KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(X)


def evaluate_model(model, X):
    """Calcule silhouette, Davies-Bouldin et tailles des clusters."""
    labels = model.labels_
    metrics = {
        "silhouette": float(
            silhouette_score(X, labels, sample_size=5000, random_state=RANDOM_STATE)
        ),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
        "tailles": pd.Series(labels).value_counts().sort_index().to_dict(),
    }
    print(f"Silhouette     : {metrics['silhouette']:.3f}")
    print(f"Davies-Bouldin : {metrics['davies_bouldin']:.3f} (plus petit = mieux)")
    print(f"Tailles        : {metrics['tailles']}")
    return metrics


def save_model(model, scaler, path="kmeans_model.joblib"):
    """Sauvegarde le modèle + le scaler (indispensable pour réutiliser le modèle)."""
    joblib.dump({"model": model, "scaler": scaler, "features": FEATURES}, path)
    print(f"Modèle sauvegardé : {path}")


def load_model(path="kmeans_model.joblib"):
    """Charge le dictionnaire {model, scaler, features} sauvegardé."""
    return joblib.load(path)


def export_clusters(df, labels, path="adult_segmentation.csv"):
    """Ajoute les clusters au dataframe et exporte en CSV (ex. pour isoler un cluster)."""
    out = df[FEATURES].copy()
    out["cluster"] = labels
    out.to_csv(path, index=False)
    print(f"Export : {path} {out.shape}")
    return out
