import argparse
import joblib
import pandas as pd
from src.features import engineer_features

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="Input CSV containing record_id and eight input columns")
    p.add_argument("--output", required=True, help="Output CSV path")
    p.add_argument("--model", default="models/final_pipeline.joblib")
    args = p.parse_args()
    df = pd.read_csv(args.input)
    model = joblib.load(args.model)
    pred = model.predict(engineer_features(df))
    pd.DataFrame({"record_id": df["record_id"], "prediction": pred}).to_csv(args.output, index=False)
if __name__ == "__main__":
    main()
