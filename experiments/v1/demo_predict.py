"""Video demo: run the final leaderboard submission (submission_v8b) exactly as uploaded, on CPU, on a few labelled
course sample photos, and print prediction, truth and error. Uses the submission's own preprocess.prepare_data and
model.get_model().predict, so this is the same code path as the leaderboard backend.
Usage (from the project root):
    .venv5190\\Scripts\\python.exe v1\\demo_predict.py                      (three default photos)
    .venv5190\\Scripts\\python.exe v1\\demo_predict.py IMG_7088.jpg IMG_7183.jpg --show
"""
import math, sys, time
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
SUB = ROOT / "submission_v8b"; SAMP = ROOT / "5190 final template" / "train"
sys.path.insert(0, str(SUB))
import preprocess                 # noqa: E402  (submission file)
import model as final_model       # noqa: E402  (submission file)


def haversine_m(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371000.0 * math.asin(math.sqrt(h))


def main(names, show=False):
    torch.set_num_threads(max(1, torch.get_num_threads()))
    print("loading the final model (submission_v8b) on CPU ...", flush=True)
    t0 = time.time(); m = final_model.get_model(); print(f"  loaded in {time.time() - t0:.1f} s\n")
    X, y = preprocess.prepare_data(str(SAMP))                       # all sample photos, CSV order
    files = pd.read_csv(SAMP / "metadata.csv")["file_name"].tolist()
    rows = []
    for nm in names:
        i = files.index(nm)
        t0 = time.time()
        with torch.no_grad():
            pred = m.predict(X[i:i + 1])[0]
        dt = time.time() - t0
        true = y[i].tolist(); err = haversine_m(pred, true)
        rows.append((nm, pred, true, err))
        print(f"{nm}: predicted ({pred[0]:.6f}, {pred[1]:.6f})   true ({true[0]:.6f}, {true[1]:.6f})   "
              f"error {err:5.1f} m   ({dt:.1f} s)", flush=True)
    print(f"\nmean error over {len(rows)} photos: {sum(r[3] for r in rows) / len(rows):.1f} m")
    if show:
        import matplotlib.pyplot as plt
        from PIL import Image, ImageOps
        fig, axs = plt.subplots(1, len(rows), figsize=(3.2 * len(rows), 4.6))
        for ax, (nm, _, _, err) in zip(list(axs) if len(rows) > 1 else [axs], rows):
            ax.imshow(ImageOps.exif_transpose(Image.open(SAMP / nm)).convert("RGB")); ax.set_axis_off()
            ax.set_title(f"{nm}\nerror {err:.1f} m")
        plt.tight_layout(); plt.show()


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args or ["IMG_6664.jpg", "IMG_7088.jpg", "IMG_7183.jpg"], show="--show" in sys.argv)
