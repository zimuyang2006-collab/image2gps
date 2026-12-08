"""Read-only diagnosis: for the hardest course samples, show the 10 photos submission_knn_mask matches,
with similarity, distance of each matched photo's camera position from the TRUE position, and heading
difference. Question: wrong building, or right building seen from a different spot?
Output: report_materials/figures/diag_<sample>.jpg and v1/diag_matches_out.txt
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe diag_matches.py
"""
import importlib.util, math, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SUB = ROOT / "submission_knn_mask"
DB_CSV, SAMP = ROOT / "dataset_all" / "train.csv", ROOT / "5190 final template" / "train"
ALL = ROOT / "dataset" / "all_photos.csv"
FIG = ROOT / "report_materials" / "figures"
TARGETS = ["IMG_7182.jpg", "IMG_7183.jpg", "IMG_6664.jpg"]
R_EARTH, TOPN = 6371000.0, 10


def hd(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def main():
    spec = importlib.util.spec_from_file_location("knn_mask_sub", SUB / "model.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["knn_mask_sub"] = mod; spec.loader.exec_module(mod)
    sub = mod.Model(SUB / "model.pt").eval(); net = sub.model
    S = sub.cfg["scale_m"]; lat0, lon0 = sub.cfg["origin"]
    db = pd.read_csv(DB_CSV); allp = pd.read_csv(ALL)
    heading = dict(zip("../dataset/" + allp.jpg.astype(str), allp.dir))
    dbxy = net.db_xy.numpy() * S
    sa = pd.read_csv(SAMP / "metadata.csv").set_index("file_name")
    lines = []
    for name in TARGETS:
        p = SAMP / name
        qh = float(Image.open(p).getexif().get_ifd(0x8825).get(17, float("nan")))
        r = sa.loc[name]
        txy = np.array([R_EARTH * math.radians(r.Longitude - lon0) * math.cos(math.radians(lat0)),
                        R_EARTH * math.radians(r.Latitude - lat0)])
        with torch.no_grad():
            x = sub._prepare(p).unsqueeze(0).float()
            f4 = net.backbone.features(x); keep = net.keep_cells(f4)
            a = (keep.float() @ net.area.flatten(1)).clamp(max=1).view(-1, 1, 7, 7)
            g = net.backbone.classifier((f4 * a).sum((2, 3), keepdim=True) / a.sum((2, 3), keepdim=True))
            s = (F.normalize(g.float(), dim=1) @ net.db_feat.t())[0]
            top = s.topk(TOPN)
            pred = np.array(sub.predict([p])[0])
        pxy = np.array([R_EARTH * math.radians(pred[1] - lon0) * math.cos(math.radians(lat0)),
                        R_EARTH * math.radians(pred[0] - lat0)])
        lines.append(f"\n{name}  heading {qh:.0f} deg  cells kept {int(keep.sum())}/9  prediction error {np.linalg.norm(pxy - txy):.1f} m")
        lines.append("rank  photo           sim    dist-to-truth(m)  heading-diff(deg)")
        tiles = []
        for rank, (sv, i) in enumerate(zip(top.values.tolist(), top.indices.tolist()), 1):
            f = db.file_name[i]; dist = float(np.linalg.norm(dbxy[i] - txy)); h = heading.get(f, float("nan"))
            dh = hd(h, qh) if not (math.isnan(h) or math.isnan(qh)) else float("nan")
            lines.append(f"{rank:4d}  {Path(f).name:14s} {sv:.3f}  {dist:10.1f}        {dh:6.0f}")
            im = ImageOps.exif_transpose(Image.open(DB_CSV.parent / f)).convert("RGB").resize((150, 200))
            t = Image.new("RGB", (150, 236), "white"); t.paste(im, (0, 36)); d = ImageDraw.Draw(t)
            d.text((3, 2), f"#{rank} sim {sv:.3f}", fill="black"); d.text((3, 18), f"{dist:.0f} m away, dh {dh:.0f}", fill="black")
            tiles.append(t)
        q = ImageOps.exif_transpose(Image.open(p)).convert("RGB").resize((150, 200))
        qt = Image.new("RGB", (150, 236), "white"); qt.paste(q, (0, 36)); d = ImageDraw.Draw(qt)
        d.text((3, 2), f"{name[4:8]} (2024)", fill="black"); d.text((3, 18), f"pred err {np.linalg.norm(pxy - txy):.0f} m", fill="black")
        canvas = Image.new("RGB", (6 * 156, 2 * 242), "white")
        for k, t in enumerate([qt] + tiles[:5] + [Image.new("RGB", (150, 236), "white")] + tiles[5:]):
            canvas.paste(t, ((k % 6) * 156, (k // 6) * 242))
        FIG.mkdir(parents=True, exist_ok=True)
        canvas.save(FIG / f"diag_{name[:-4]}.jpg", quality=88)
    out = "\n".join(lines); print(out)
    (HERE / "diag_matches_out.txt").write_text(out + "\n", encoding="utf-8")
    print("pictures in", FIG)


if __name__ == "__main__":
    main()
