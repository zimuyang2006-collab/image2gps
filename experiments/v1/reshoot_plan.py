"""Re-shooting plan v2 (priorities + new stations + ordered list), built on report_materials/results/reshoot_list.csv
(stations, existing headings, missing along-path directions; from v1/coverage_directions.py).
Priority 1 (red)    : stations within 40 m of a course sample (the test photos seem to cluster there) -> all 8 directions
Priority 2 (orange) : >= 2 missing along-path directions, or within 12 m of a holdout photo the v6.1 pipeline got > 25 m
                      wrong (sparse holdout; cached features + LoFTR pairs, no GPU) -> missing directions (+ all 8 if near
                      a holdout failure)
Priority 3 (yellow) : 1 missing direction -> that direction
NEW stations (purple +): midpoints of walkable gaps, i.e. neighbouring stations 10-20 m apart with no station within 3 m
                      of the segment between them -> all 8 directions
Order inside a priority: greedy nearest-neighbour walk, starting at the sample area.
Outputs: report_materials/results/reshoot_map_v2.png, report_materials/results/reshoot_plan_v2.csv
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe reshoot_plan.py
"""
import math, pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; OUT = ROOT / "report_materials" / "results"
R = 6371000.0
COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def words(degs):
    return " ".join(f"{COMPASS[int(((d + 22.5) % 360) // 45)]}({d:.0f})" for d in degs)


def holdout_failures(al, P):
    """Positions of sparse-holdout queries the v6.1 pipeline (cnx+vlad+salad, LoFTR 320, K 7, m 20, rule 0.3 / 2) got > 25 m wrong."""
    ho = ROOT / "dataset_holdout"; tr = pd.read_csv(ho / "train.csv"); va = pd.read_csv(ho / "val.csv")
    row = {f: i for i, f in enumerate(al.file_name)}
    itr = np.array([row[f] for f in tr.file_name]); iva = np.array([row[f] for f in va.file_name])
    feats = [np.load(HERE / "feat_dho.npz")["db"], np.load(HERE / "holdout_vlad322_ho.npy"), np.load(HERE / "salad_sq322.npz")["db"]]
    pc = pickle.loads((HERE / "holdout_pc320.pkl").read_bytes())
    z = lambda s: (s - s.mean()) / s.std(); bad = []
    for q in iva:
        s = sum(z(f[q] @ f[itr].T) for f in feats); o = itr[np.argsort(-s)][:7]; sv = np.sort(s)[::-1][:3]
        w3 = np.exp((sv - sv[0]) / 0.2); w3 /= w3.sum(); A = w3 @ P[o[:3]]
        v = np.array([pc.get((q, c), 0) for c in o], dtype=float); b = v.max()
        if b >= 20:
            sel = v >= max(20, 0.3 * b); w = v[sel] ** 2; p = (w @ P[o[sel]]) / w.sum()
        else:
            p = A
        if np.linalg.norm(p - P[q]) > 25:
            bad.append(P[q])
    return np.array(bad).reshape(-1, 2)


def main():
    st = pd.read_csv(OUT / "reshoot_list.csv").fillna("")
    al = pd.read_csv(ROOT / "dataset_all" / "train.csv"); sa = pd.read_csv(ROOT / "5190 final template" / "train" / "metadata.csv")
    lat0, lon0 = al.Latitude.mean(), al.Longitude.mean(); c0 = math.cos(math.radians(lat0))
    xy = lambda la, lo: np.stack([R * np.radians(np.asarray(lo, float) - lon0) * c0, R * np.radians(np.asarray(la, float) - lat0)], -1)
    ll = lambda p: (lat0 + math.degrees(p[1] / R), lon0 + math.degrees(p[0] / (R * c0)))
    S = xy(st.latitude, st.longitude); Q = xy(sa.Latitude, sa.Longitude); P = xy(al.Latitude, al.Longitude)
    parse = lambda s: [float(x) for x in str(s).split()] if str(s).strip() else []
    miss = [parse(s) for s in st.MISSING_dirs_deg]; head = [parse(s) for s in st.headings_deg]
    bad = holdout_failures(al, P)
    near_sample = np.linalg.norm(S[:, None] - Q[None], axis=-1).min(1) <= 40
    near_bad = (np.linalg.norm(S[:, None] - bad[None], axis=-1).min(1) <= 12) if len(bad) else np.zeros(len(S), bool)

    # new stations in walkable gaps
    D = np.linalg.norm(S[:, None] - S[None], axis=-1); gaps = []
    for i in range(len(S)):
        for j in range(i + 1, len(S)):
            if not 10 < D[i, j] <= 20:
                continue
            u = (S[j] - S[i]) / D[i, j]; ok = True
            for k in range(len(S)):
                if k in (i, j):
                    continue
                t = (S[k] - S[i]) @ u
                if 0 < t < D[i, j] and abs((S[k] - S[i]) @ np.array([-u[1], u[0]])) <= 3:
                    ok = False; break
            if ok and (D[i, j] <= np.sort(D[i])[1:4].max() or D[i, j] <= np.sort(D[j])[1:4].max()):
                m = (S[i] + S[j]) / 2
                if all(np.linalg.norm(m - g) > 5 for g in gaps):
                    gaps.append(m)
    gaps = np.array(gaps).reshape(-1, 2)

    items = []   # (priority, xy, label, what)
    for s in range(len(S)):
        if near_sample[s]:
            items.append((1, S[s], f"station {s}", "ALL 8 directions (sample area)"))
        elif len(miss[s]) >= 2 or near_bad[s]:
            what = ("missing " + words(miss[s])) if miss[s] else ""
            if near_bad[s]:
                what = (what + "; " if what else "") + "ALL 8 directions (holdout failure nearby)"
            items.append((2, S[s], f"station {s}", what))
        elif len(miss[s]) == 1:
            items.append((3, S[s], f"station {s}", "missing " + words(miss[s])))
    for g in gaps:
        pr = 1 if np.linalg.norm(Q - g, axis=1).min() <= 40 else 2
        items.append((pr, g, "NEW station", "ALL 8 directions (gap between stations)"))

    rows, cur = [], Q.mean(0)
    for pr in (1, 2, 3):
        todo = [it for it in items if it[0] == pr]
        while todo:
            k = int(np.argmin([np.linalg.norm(it[1] - cur) for it in todo])); it = todo.pop(k); cur = it[1]
            la, lo = ll(it[1])
            rows.append(dict(order=len(rows) + 1, priority=pr, where=it[2], latitude=round(la, 7), longitude=round(lo, 7),
                             shoot=it[3]))
    plan = pd.DataFrame(rows); plan.to_csv(OUT / "reshoot_plan_v2.csv", index=False)

    fig, ax = plt.subplots(figsize=(14, 14), dpi=110)
    col = {1: "#d62728", 2: "#ff7f0e", 3: "#e6c229"}
    for s in range(len(S)):
        for h in head[s]:
            a = math.radians(h); ax.plot([S[s, 0], S[s, 0] + 3 * math.sin(a)], [S[s, 1], S[s, 1] + 3 * math.cos(a)],
                                         color="#4a78c8", lw=0.8, alpha=0.6)
    ax.scatter(S[:, 0], S[:, 1], s=10, c="black", zorder=3, label="existing station")
    for it in items:
        if it[2].startswith("station"):
            ax.scatter(*it[1], s=110, facecolors="none", edgecolors=col[it[0]], linewidths=2.2, zorder=4)
    for s in range(len(S)):
        for b in miss[s]:
            a = math.radians(b)
            ax.annotate("", xy=(S[s, 0] + 6 * math.sin(a), S[s, 1] + 6 * math.cos(a)), xytext=tuple(S[s]),
                        arrowprops=dict(arrowstyle="-|>", color="#d62728", lw=1.6), zorder=5)
    if len(gaps):
        ax.scatter(gaps[:, 0], gaps[:, 1], s=140, marker="P", c="#8e44ad", zorder=6, label="NEW station (gap)")
    ax.scatter(Q[:, 0], Q[:, 1], s=220, marker="*", c="#d62728", edgecolors="black", zorder=7, label="course sample")
    for q in np.unique(np.round(Q), axis=0):
        ax.add_patch(plt.Circle(q, 40, color="#d62728", fill=False, ls="--", lw=1.2))
    if len(bad):
        ax.scatter(bad[:, 0], bad[:, 1], s=90, marker="x", c="#7f0000", zorder=7, label="holdout failure (> 25 m)")
    for _, r in plan.iterrows():
        p = xy([r.latitude], [r.longitude])[0]
        ax.text(p[0] + 1.5, p[1] + 1.5, str(r.order), fontsize=7, color=col[r.priority], weight="bold", zorder=8)
    for pr, name in ((1, "priority 1 (sample area: all 8 dirs)"), (2, "priority 2 (>=2 missing / near failure)"),
                     (3, "priority 3 (1 missing)")):
        ax.scatter([], [], s=110, facecolors="none", edgecolors=col[pr], linewidths=2.2, label=name)
    ax.plot([], [], color="#4a78c8", label="existing photo heading"); ax.plot([], [], color="#d62728", label="MISSING direction (arrow)")
    ax.set_aspect("equal"); ax.grid(alpha=0.25); ax.set_xlabel("east (m)"); ax.set_ylabel("north (m)")
    ax.set_title("Re-shooting plan v2 (north up; numbers = shooting order, see reshoot_plan_v2.csv)")
    ax.legend(loc="upper left", fontsize=9, framealpha=0.9)
    fig.tight_layout(); fig.savefig(OUT / "reshoot_map_v2.png"); plt.close(fig)
    cnt = plan.priority.value_counts().sort_index().to_dict()
    print(f"plan: {len(plan)} stops {cnt}; new stations {len(gaps)}; holdout failures {len(bad)}; "
          f"sample-area stations {int(near_sample.sum())}")


if __name__ == "__main__":
    main()
