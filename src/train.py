import os, joblib, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

import mlflow
import mlflow.sklearn

TRAIN = "data/train.csv"; MODELS = "models"
os.makedirs(MODELS, exist_ok=True)

mlflow.set_experiment("Analyse de Sentiments Twitter")

def make_lr():
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=50000, ngram_range=(1,2))),
        ("clf", LogisticRegression(max_iter=1000))
    ])

def make_nb():
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=50000, ngram_range=(1,2))),
        ("clf", MultinomialNB())
    ])

def log_pipeline_params(pipeline):
    params = pipeline.get_params()
    tfidf = params["tfidf"]
    mlflow.log_param("tfidf_max_features", tfidf.max_features)
    mlflow.log_param("tfidf_ngram_min", tfidf.ngram_range[0])
    mlflow.log_param("tfidf_ngram_max", tfidf.ngram_range[1])

if __name__ == "__main__":
    df = pd.read_csv(TRAIN)
    X, y = df["text"].astype(str), df["sentiment"]

    # --- Régression Logistique ---
    with mlflow.start_run(run_name="LogisticRegression-Train"):
        lr = make_lr()
        log_pipeline_params(lr)
        mlflow.log_param("model_type", "LogisticRegression")
        lr.fit(X, y)
        local_path = os.path.join(MODELS, "logistic_regression_pipeline.joblib")
        joblib.dump(lr, local_path)
        mlflow.sklearn.log_model(lr, artifact_path="lr_pipeline")
        print("→ Modèle LR sauvegardé.")

    # --- Naive Bayes ---
    with mlflow.start_run(run_name="NaiveBayes-Train"):
        nb = make_nb()
        log_pipeline_params(nb)
        mlflow.log_param("model_type", "NaiveBayes")
        nb.fit(X, y)
        local_path = os.path.join(MODELS, "naive_bayes_pipeline.joblib")
        joblib.dump(nb, local_path)
        mlflow.sklearn.log_model(nb, artifact_path="nb_pipeline")
        print("→ Modèle NB sauvegardé.")
