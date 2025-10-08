import os, joblib, pandas as pd
from sklearn.metrics import classification_report
import mlflow

TEST = "data/test.csv"; MODELS = "models"

mlflow.set_experiment("Analyse de Sentiments Twitter")

def run(model_file, X, y, name, run_name):
    clf = joblib.load(os.path.join(MODELS, model_file))
    pred = clf.predict(X)
    report = classification_report(y, pred, target_names=["Négatif","Positif"], digits=4, output_dict=True)

    print(f"\n--- {name} ---")
    print(classification_report(y, pred, target_names=["Négatif","Positif"], digits=4))

    with mlflow.start_run(run_name=run_name):
        # log metrics clés
        mlflow.log_metric("accuracy", report["accuracy"])
        mlflow.log_metric("f1_weighted", report["weighted avg"]["f1-score"])
        mlflow.log_metric("precision_weighted", report["weighted avg"]["precision"])
        mlflow.log_metric("recall_weighted", report["weighted avg"]["recall"])

if __name__ == "__main__":
    df = pd.read_csv(TEST)
    X, y = df["text"].astype(str), df["sentiment"]
    run("logistic_regression_pipeline.joblib", X, y, "Régression Logistique", "LogisticRegression-Eval")
    run("naive_bayes_pipeline.joblib",        X, y, "Naive Bayes",            "NaiveBayes-Eval")
