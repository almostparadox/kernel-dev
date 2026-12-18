import os
import sys
from pathlib import Path

PROJECT = Path(
    os.environ.get(
        "LADDER_PROJECT", str(Path.home() / "Private/kaggle-workspace/inference-ladder")
    )
)

if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
