"""Evaluate the validation-selected model once on the held-out test split."""
import json
from src.evaluation import evaluate


if __name__ == "__main__": print(json.dumps(evaluate(), indent=2))
