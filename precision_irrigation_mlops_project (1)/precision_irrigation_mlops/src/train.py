"""Train/validate on versioned data, select on validation RMSE, then locked tests."""
from pathlib import Path
import json, argparse, joblib
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from src.features import engineer_features
from src.pipeline import make_pipeline, candidates

TARGET = "water_requirement_m3"
def split_data(df):
    train, temp = train_test_split(df, test_size=0.4, random_state=21)
    val, test = train_test_split(temp, test_size=0.5, random_state=21)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)

def metrics(y, pred):
    return {"rmse": float(mean_squared_error(y, pred)**0.5),
            "mae": float(mean_absolute_error(y, pred)),
            "r2": float(r2_score(y, pred))}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/raw")
    p.add_argument("--model-dir", default="models")
    p.add_argument("--tracking-uri", default="mlruns")
    args = p.parse_args()
    model_dir = Path(args.model_dir); model_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///mlflow.db" if args.tracking_uri == "mlruns" else args.tracking_uri)
    mlflow.set_experiment("precision-irrigation")
    versions = {v: pd.read_csv(Path(args.data_dir)/f"{v.lower()}.csv") for v in ["V1","V2"]}
    splits = {v: split_data(df) for v, df in versions.items()}
    # Persist reusable engineered feature store with labels kept separate.
    for v, df in versions.items():
        feat = engineer_features(df)
        feat.insert(0, "record_id", df["record_id"])
        feat[TARGET] = df[TARGET].values
        feat.to_csv(f"data/features/{v.lower()}_features.csv", index=False)

    # Train on combined V1/V2 training partitions; evaluate validation by version.
    train = pd.concat([splits[v][0] for v in versions], ignore_index=True)
    y_train = train[TARGET]
    X_train = engineer_features(train)
    valsets = {v: splits[v][1] for v in versions}
    experiments = []
    model_specs = candidates()
    # Explicit tuning of ExtraTrees; choose settings only on validation.
    model_specs["extra_trees_tuned"] = ExtraTreesRegressor(
        n_estimators=650, min_samples_leaf=1, max_features=1.0,
        bootstrap=False, random_state=43, n_jobs=-1)
    best = None
    best_run_id = None
    for name, estimator in model_specs.items():
        pipe = make_pipeline(estimator)
        with mlflow.start_run(run_name=name):
            pipe.fit(X_train, y_train)
            val_results = {}
            all_y, all_p = [], []
            for v, df in valsets.items():
                Xv = engineer_features(df)
                pred = pipe.predict(Xv)
                val_results[v] = metrics(df[TARGET], pred)
                all_y.extend(df[TARGET].tolist()); all_p.extend(pred.tolist())
            pooled = metrics(np.array(all_y), np.array(all_p))
            mlflow.log_param("model", name)
            mlflow.log_param("training_versions", "V1+V2")
            mlflow.log_param("train_records", len(train))
            mlflow.log_metrics({f"val_{k}": val for k, val in pooled.items()})
            mlflow.log_metrics({f"val_{v}_{k}": val for v, m in val_results.items() for k, val in m.items()})
            model_info = mlflow.sklearn.log_model(pipe, artifact_path="model")
            run_id = mlflow.active_run().info.run_id
            row = {"name": name, "validation_pooled": pooled, "validation_by_version": val_results}
            experiments.append(row)
            if best is None or pooled["rmse"] < best["validation_pooled"]["rmse"]:
                best = row
                best_run_id = run_id
                joblib.dump(pipe, model_dir/"final_pipeline.joblib")
    # Register the selected validation winner in the MLflow Model Registry.
    registered = mlflow.register_model(f"runs:/{best_run_id}/model", "IrrigationWaterRequirement")
    print(f"Registered model version: {registered.version}")
    # Locked tests are touched only after selection is complete.
    final_pipe = joblib.load(model_dir/"final_pipeline.joblib")
    report = {"selected_model": best["name"], "experiments": experiments, "test": {}}
    for v, df in versions.items():
        test = splits[v][2]
        report["test"][v] = metrics(test[TARGET], final_pipe.predict(engineer_features(test)))
    pooled_test = pd.concat([splits[v][2] for v in versions], ignore_index=True)
    report["test"]["pooled"] = metrics(pooled_test[TARGET], final_pipe.predict(engineer_features(pooled_test)))
    # Ridge baseline, separately fitted on same training partition.
    baseline = make_pipeline(candidates()["ridge"]).fit(X_train, y_train)
    report["baseline_test"] = {}
    for v, df in versions.items():
        test = splits[v][2]
        report["baseline_test"][v] = metrics(test[TARGET], baseline.predict(engineer_features(test)))
    report["baseline_test"]["pooled"] = metrics(pooled_test[TARGET], baseline.predict(engineer_features(pooled_test)))
    (Path("reports")).mkdir(exist_ok=True)
    Path("reports/metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
if __name__ == "__main__":
    main()
