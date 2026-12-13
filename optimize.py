"""Run bounded, training-only grouped cross-validation hyperparameter search."""
import argparse,json
from src.optimization import optimize_svm


if __name__ == "__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--trials",type=int,default=2); args=parser.parse_args()
    print(json.dumps(optimize_svm(args.trials),indent=2))
