"""Official interPlan check/evaluate entry point; does not start a model service."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ep_driver_interplan.launch import main

if __name__ == "__main__":
    raise SystemExit(main())
