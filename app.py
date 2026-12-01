from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import model_pipeline
from model_pipeline import (
    predict_income,
    prepare_data,
    train_model,
    save_model,
    evaluate_model,
)

app = FastAPI(title="API Segmentation Adult K-Means")


class PersonInput(BaseModel):
    age: int = 39
    education_num: int = 13
    marital_status: str = "Never-married"
    sex: str = "Male"
    capital_gain: int = 2174
    capital_loss: int = 0
    hours_per_week: int = 40


class PredictionResponse(BaseModel):
    cluster: int = Field(..., example=2, description="Numéro du cluster K-Means")
    prediction: int = Field(..., example=1, description="1 si revenu >50K, 0 si revenu <=50K")
    income: str = Field(..., example=">50K", description="Catégorie de revenu estimée (>50K ou <=50K)")
    prob_over_50k: float = Field(..., example=62.0, description="Pourcentage de >50K dans ce cluster")
    message: str = Field(
        ...,
        example="Revenu annuel estimé supérieur à 50K$ (Cluster 2 - 62.0% de >50K)",
        description="Phrase explicative claire du résultat",
    )


class RetrainInput(BaseModel):
    k: int = Field(default=4, ge=2, description="Nombre de clusters (k >= 2)")


@app.get("/")
def home():
    return {"message": "API K-Means opérationnelle"}


@app.post("/predict", response_model=PredictionResponse)
def predict(person: PersonInput):
    try:
        data = {
            "age": person.age,
            "education-num": person.education_num,
            "marital-status": person.marital_status,
            "sex": person.sex,
            "capital-gain": person.capital_gain,
            "capital-loss": person.capital_loss,
            "hours-per-week": person.hours_per_week,
        }
        res = predict_income(data)
        pred_int = 1 if res["income"] == ">50K" else 0
        if pred_int == 1:
            msg = f"Revenu annuel estimé supérieur à 50K$ (Cluster {res['cluster']} - {res['prob_over_50k']}% de >50K)"
        else:
            msg = f"Revenu annuel estimé inférieur ou égal à 50K$ (Cluster {res['cluster']} - {res['prob_over_50k']}% de >50K)"

        return PredictionResponse(
            cluster=res["cluster"],
            prediction=pred_int,
            income=res["income"],
            prob_over_50k=res["prob_over_50k"],
            message=msg,
        )
    except FileNotFoundError:
        raise HTTPException(status_code=500, detail="Modèle introuvable sur le serveur.")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Erreur lors de la prédiction : {str(e)}")


@app.post("/retrain")
def retrain(params: RetrainInput):
    try:
        df, X, scaler = prepare_data("adult.data")
        model = train_model(X, k=params.k)
        save_model(model, scaler, "kmeans_model.joblib")
        model_pipeline._CLUSTER_INCOME_MAP = None
        metrics = evaluate_model(model, X)
        return {
            "message": f"Modèle ré-entraîné avec succès (k={params.k})",
            "metrics": metrics,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors du ré-entraînement : {str(e)}")
