"""Command-line training example: python train.py data/sample_students.csv"""
import argparse
import pandas as pd
from src.data_loader import detect_target
from src.training import train_workflow

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", nargs="?", default="data/sample_students.csv")
    parser.add_argument("--target", default=None)
    parser.add_argument("--metric", choices=["f1", "accuracy", "recall"], default="f1")
    args = parser.parse_args()
    df = pd.read_csv(args.csv)
    target = args.target or detect_target(df.columns)
    result = train_workflow(df, target, metric=args.metric)
    print("Champion:", result["report"]["champion"])
    print("Test metrics:", result["report"]["test_metrics"])
    print("Saved:", result["model_path"])

if __name__ == "__main__":
    main()
