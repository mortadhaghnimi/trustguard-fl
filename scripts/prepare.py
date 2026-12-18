"""Run from repository root with python -m scripts.prepare."""

import json

from src.data import prepare

if __name__ == "__main__":
    print(json.dumps(prepare({"train": 0, "test": 0}, download=True)[-1], indent=2))
