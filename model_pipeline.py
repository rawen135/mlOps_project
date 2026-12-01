"""Pipeline de segmentation (Adult / K-Means) modularisé à partir du notebook AML."""

import numpy as np
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

# Configuration de MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Adult_KMeans_Segmentation")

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
    """Entraîne un K-Means à k clusters et enregistre le run dans MLflow."""
    if k < 2:
        raise ValueError("k doit être >= 2")

    if mlflow.active_run() is not None:
        mlflow.end_run()

    mlflow.start_run(run_name=f"KMeans_k_{k}")

    n_init = 20
    mlflow.log_param("n_clusters", k)
    mlflow.log_param("n_init", n_init)
    mlflow.log_param("random_state", RANDOM_STATE)
    mlflow.log_param("features_count", len(FEATURES))

    model = KMeans(n_clusters=k, n_init=n_init, random_state=RANDOM_STATE).fit(X)

    mlflow.sklearn.log_model(model, artifact_path="kmeans_model")
    return model


def evaluate_model(model, X):
    """Calcule silhouette, Davies-Bouldin, tailles des clusters et log dans MLflow."""
    labels = model.labels_
    sil_score = float(
        silhouette_score(X, labels, sample_size=5000, random_state=RANDOM_STATE)
    )
    db_score = float(davies_bouldin_score(X, labels))
    tailles = pd.Series(labels).value_counts().sort_index().to_dict()

    metrics = {
        "silhouette": sil_score,
        "davies_bouldin": db_score,
        "tailles": tailles,
    }

    if mlflow.active_run() is not None:
        mlflow.log_metric("silhouette", sil_score)
        mlflow.log_metric("davies_bouldin", db_score)
        for cluster_id, count in tailles.items():
            mlflow.log_metric(f"cluster_{cluster_id}_size", count)

    print(f"Silhouette     : {metrics['silhouette']:.3f}")
    print(f"Davies-Bouldin : {metrics['davies_bouldin']:.3f} (plus petit = mieux)")
    print(f"Tailles        : {metrics['tailles']}")
    return metrics


def save_model(model, scaler, path="kmeans_model.joblib"):
    """Sauvegarde le modèle + le scaler et l'ajoute comme artefact MLflow."""
    joblib.dump({"model": model, "scaler": scaler, "features": FEATURES}, path)
    if mlflow.active_run() is not None:
        mlflow.log_artifact(path)
    print(f"Modèle sauvegardé : {path}")


def load_model(path="kmeans_model.joblib"):
    """Charge le dictionnaire {model, scaler, features} sauvegardé."""
    return joblib.load(path)


def export_clusters(df, labels, path="adult_segmentation.csv"):
    """Ajoute les clusters au dataframe, exporte en CSV et log l'artefact MLflow."""
    out = df[FEATURES].copy()
    out["cluster"] = labels
    out.to_csv(path, index=False)

    if mlflow.active_run() is not None:
        mlflow.log_artifact(path)
        mlflow.end_run()

    print(f"Export : {path} {out.shape}")
    return out


def predict_cluster(data: dict, model_path="kmeans_model.joblib") -> int:
    """Prédit le cluster d'un individu à partir d'un dictionnaire de données brutes."""
    bundle = load_model(model_path)
    model = bundle["model"]
    scaler = bundle["scaler"]
    features = bundle["features"]

    df = pd.DataFrame([data])
    df["capital_gain_log"] = np.log1p(df["capital-gain"])
    df["capital_loss_log"] = np.log1p(df["capital-loss"])
    capital_net = df["capital-gain"] - df["capital-loss"]
    df["capital_net_log"] = np.sign(capital_net) * np.log1p(capital_net.abs())
    df["married"] = df["marital-status"].astype(str).str.startswith("Married").astype(int)
    df["sex_enc"] = df["sex"].map({"Female": 0, "Male": 1}).fillna(0)

    X = pd.DataFrame(scaler.transform(df[features]), columns=features)
    cluster = model.predict(X)[0]
    return int(cluster)


_CLUSTER_INCOME_MAP = None


def get_cluster_income_map(model, scaler, features, data_path="adult.data"):
    """Associe chaque cluster à la classe de revenu majoritaire ('>50K' ou '<=50K')."""
    global _CLUSTER_INCOME_MAP
    if _CLUSTER_INCOME_MAP is not None:
        return _CLUSTER_INCOME_MAP

    df, X, _ = prepare_data(data_path)
    X_scaled = pd.DataFrame(scaler.transform(df[features]), columns=features)
    clusters = model.predict(X_scaled)
    df["cluster"] = clusters
    df["income_clean"] = df["income"].astype(str).str.strip().str.rstrip(".")

    mapping = {}
    for c_id, group in df.groupby("cluster"):
        majority_income = group["income_clean"].value_counts().idxmax()
        pct_over_50k = round((group["income_clean"] == ">50K").mean() * 100, 1)
        mapping[int(c_id)] = {
            "income": majority_income,
            "prob_over_50k": pct_over_50k,
        }
    _CLUSTER_INCOME_MAP = mapping
    return mapping


def predict_income(data: dict, model_path="kmeans_model.joblib") -> dict:
    """Prédit le cluster et déduit si le revenu est '>50K' ou '<=50K'."""
    bundle = load_model(model_path)
    model = bundle["model"]
    scaler = bundle["scaler"]
    features = bundle["features"]

    df = pd.DataFrame([data])
    df["capital_gain_log"] = np.log1p(df["capital-gain"])
    df["capital_loss_log"] = np.log1p(df["capital-loss"])
    capital_net = df["capital-gain"] - df["capital-loss"]
    df["capital_net_log"] = np.sign(capital_net) * np.log1p(capital_net.abs())
    df["married"] = df["marital-status"].astype(str).str.startswith("Married").astype(int)
    df["sex_enc"] = df["sex"].map({"Female": 0, "Male": 1}).fillna(0)

    X = pd.DataFrame(scaler.transform(df[features]), columns=features)
    cluster_id = int(model.predict(X)[0])

    income_map = get_cluster_income_map(model, scaler, features)
    info = income_map.get(cluster_id, {"income": "<=50K", "prob_over_50k": 0.0})

    return {
        "cluster": cluster_id,
        "income": info["income"],
        "prob_over_50k": info["prob_over_50k"],
    }
