"""Train ML or deep-learning candidates. Full training is deliberately explicit."""
import argparse, json, sys

# Keras renders a Unicode download progress bar on Windows. When this script is
# launched from some shells, Python ignores PYTHONIOENCODING and keeps cp1252.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, OSError):
    pass

from src.training import train_ml, train_dl, train_deep_embedding_xgb


def main():
    p = argparse.ArgumentParser(); p.add_argument("--mode", choices=["smoke", "ml", "dl", "hybrid"], default="smoke")
    p.add_argument("--model", default=None,help="DL architecture or one ML candidate: svm_rbf, random_forest, xgboost")
    p.add_argument("--smoke-dl",action="store_true",help="Run a one-epoch tiny DL pipeline check; writes only under models/smoke")
    args = p.parse_args()
    if args.mode in {"smoke", "ml"}:
        result = train_ml(smoke=args.mode == "smoke",model_names=[args.model] if args.model else None)
    elif args.mode == "hybrid": result=train_deep_embedding_xgb()
    else: result = train_dl(args.model or "efficientnetb0", smoke=args.smoke_dl)
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
