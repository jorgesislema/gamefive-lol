import importlib
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC))

main = importlib.import_module("gamefive.ui.app").main

if __name__ == "__main__":
    main()