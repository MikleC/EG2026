from __future__ import annotations

import argparse
import hashlib
import json

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
from mlflow.models import infer_signature
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score

from telemetry import FEATURES, ROOT
from simulate import SEED
DATA = ROOT / "data"
OUT = ROOT / "results"
MODEL_NAME = "extrusion_telemetry"


def dump_json(data, path):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scores(y, guess):
    tn, fp, fn, tp = confusion_matrix(y, guess, labels=[0, 1]).ravel()
    return {
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "f1": float(f1_score(y, guess, zero_division=0)),
        "precision": float(precision_score(y, guess, zero_division=0)),
        "recall": float(recall_score(y, guess, zero_division=0)),
    }


def train():
    OUT.mkdir(exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    mlflow.set_tracking_uri("sqlite:///" + (ROOT / "mlflow.db").as_posix())
    mlflow.set_experiment(MODEL_NAME)
    df = pd.read_csv(DATA / "train.csv")
    x, y = df[list(FEATURES)], df["target"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    forest = GridSearchCV(
        RandomForestClassifier(random_state=SEED, n_jobs=1),
        {"n_estimators": [80, 120], "max_depth": [5, None], "min_samples_leaf": [2, 4, 8]},
        scoring="f1", cv=cv, n_jobs=1,
    )
    with mlflow.start_run(run_name="Сравнение моделей на обучающих окнах") as parent:
        mlflow.log_params({"seed": SEED, "cv_folds": 5, "train_windows": len(df)})
        mlflow.set_tag("train_sha256", sha256(DATA / "train.csv"))
        with mlflow.start_run(run_name="RandomForest + GridSearchCV", nested=True):
            forest.fit(x, y)
            mlflow.log_params(forest.best_params_)
            mlflow.log_metric("cv_f1", forest.best_score_)
            cv_table = pd.DataFrame(forest.cv_results_)
            cv_table[["param_n_estimators", "param_max_depth", "param_min_samples_leaf", "mean_test_score", "std_test_score"]].to_csv(
                OUT / "grid_scores.csv", index=False,
            )
            mlflow.log_artifact(str(OUT / "grid_scores.csv"))

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))

        def objective(trial):
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 60, 140, step=20),
                "max_depth": trial.suggest_int("max_depth", 2, 4),
                "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.20, log=True),
            }
            with mlflow.start_run(run_name=f"GBC trial {trial.number}", nested=True):
                value = float(np.mean(cross_val_score(
                    GradientBoostingClassifier(random_state=SEED, **params), x, y,
                    cv=cv, scoring="f1", n_jobs=1,
                )))
                mlflow.log_params(params)
                mlflow.log_metric("cv_f1", value)
            return value

        study.optimize(objective, n_trials=10, n_jobs=1)
        study.trials_dataframe().to_csv(OUT / "optuna_scores.csv", index=False)
        mlflow.log_artifact(str(OUT / "optuna_scores.csv"))
        choices = [
            ("Случайный лес", float(forest.best_score_), forest.best_params_, forest.best_estimator_),
            ("Градиентный бустинг", float(study.best_value), study.best_params,
             GradientBoostingClassifier(random_state=SEED, **study.best_params)),
        ]
        name, score, params, chosen = max(choices, key=lambda item: item[1])
        chosen.fit(x, y)
        joblib.dump(chosen, OUT / "model.joblib", compress=3)
        table = [{"model": label, "cv_f1": s, "params": p} for label, s, p, _ in choices]
        mlflow.log_params({"chosen_family": type(chosen).__name__, **params})
        mlflow.log_metric("chosen_cv_f1", score)
        logged = mlflow.sklearn.log_model(
            chosen, name="model", signature=infer_signature(x, chosen.predict(x)),
            input_example=x.head(3), pip_requirements=["scikit-learn==" + sklearn_version],
        )
        version = mlflow.register_model(logged.model_uri, MODEL_NAME)
        client = mlflow.MlflowClient()
        client.set_registered_model_alias(MODEL_NAME, "candidate", version.version)
        registered = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@candidate")
        if not np.array_equal(registered.predict(x.head(20)), chosen.predict(x.head(20))):
            raise RuntimeError("Решения модели из реестра расходятся с локальными")
        dump_json({
            "winner": name, "best_cv_f1": score, "candidates": table,
            "model_registry": MODEL_NAME, "model_version": version.version,
            "run_id": parent.info.run_id, "train_sha256": sha256(DATA / "train.csv"),
        }, OUT / "training.json")


def evaluate():
    df = pd.read_csv(DATA / "test.csv")
    chosen = joblib.load(OUT / "model.joblib")
    guess = chosen.predict(df[list(FEATURES)])
    df["score"] = chosen.predict_proba(df[list(FEATURES)])[:, 1]
    df["alert"] = guess
    df[["window", "scenario", "target", "rule", "score", "alert"]].to_csv(OUT / "predictions.csv", index=False)
    dump_json({
        "n": len(df),
        "rule": scores(df["target"], df["rule"]),
        "model": scores(df["target"], guess),
        "by_scenario": {
            name: {"n": len(group), "rule": int(group["rule"].sum()), "model": int(group["alert"].sum())}
            for name, group in df.groupby("scenario")
        },
        "test_sha256": sha256(DATA / "test.csv"),
    }, OUT / "evaluation.json")


def monitor():
    from evidently import DataDefinition, Dataset, Report
    from evidently.metrics import ValueDrift

    OUT.mkdir(exist_ok=True)
    vals = pd.read_csv(DATA / "drift.csv", encoding="utf-8-sig")
    column = "temperature_c"
    definition = DataDefinition(numerical_columns=[column])
    vals[column] = vals["value"].astype(float)
    reference = Dataset.from_pandas(vals.loc[vals["group"] == "reference", [column]], definition)
    results = {}
    files = ("evidently_control", "evidently_changed")
    for group, file in zip(("control", "changed"), files):
        current = Dataset.from_pandas(vals.loc[vals["group"] == group, [column]], definition)
        snapshot = Report([ValueDrift(column=column, method="ks", threshold=0.05)]).run(current, reference)
        snapshot.save_html(str(OUT / (file + ".html")))
        record = snapshot.dict()["metrics"][0]
        dump_json(record, OUT / (file + ".json"))
        results[group] = record["value"]
    dump_json(results, OUT / "drift_summary.json")


if __name__ == "__main__":
    commands = {"train": train, "evaluate": evaluate, "monitor": monitor}
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=commands)
    args = parser.parse_args()
    commands[args.stage]()
