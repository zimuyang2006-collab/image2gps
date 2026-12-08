"""Same as dino_features.py but at long edge 448 and 518 (variants cls/mean/gem/clsmean; meanmask = mean for the db).
Writes v1/dino_<variant><L>.npz. Prints CPU time per photo (8 threads).
Usage (from v1, TORCH_HOME=../dinov2_env/torch_home):  ..\\.venv5190\\Scripts\\python.exe dino_features_hi.py
"""
import sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dino_features as dfe   # reuse its helpers by running a patched main


def main():
    import numpy as np, torch
    src = (HERE / "dino_features.py").read_text(encoding="utf-8")
    src = src.replace("for L in (224, 322):", "for L in (448, 518):")
    ns = {"__name__": "dino_hi", "__file__": str(HERE / "dino_features.py")}
    exec(compile(src, "dino_features_hi", "exec"), ns)
    ns["main"]()


if __name__ == "__main__":
    main()
