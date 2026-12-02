"""Compatibility entry: full MathVista fixed holdout (all answer types)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mathvista_blip_eval import main
if __name__ == '__main__':
    main()
