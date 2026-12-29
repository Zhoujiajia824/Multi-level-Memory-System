"""Run EP-Plan with nuPlan devkit v1.2. No simulation without --run."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from ep_driver_nuplan.launch import main

if __name__=='__main__':
    raise SystemExit(main())
