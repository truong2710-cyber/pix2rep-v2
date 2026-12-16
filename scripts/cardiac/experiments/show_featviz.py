"""Draws the feature-space t-SNE (output/featviz, from explore_featviz.py) directly in a truecolor terminal.
Each half-block cell takes the class with the most points in it; darker = denser.
usage: python scripts/cardiac/experiments/show_featviz.py [--width 52] [--rows 26]
"""
import argparse, json
import numpy as np

COL = {"background": (180, 180, 180), "LV": (37, 125, 224), "myocardium": (244, 114, 48), "LA": (0, 184, 148), "RV": (242, 166, 0)}
CL = {"CAMUS": ["background", "LV", "myocardium", "LA"], "ACDC": ["background", "RV", "myocardium", "LV"]}
D = "output/featviz"


def raster(Y, y, ds, w, h):
    lo, hi = Y.min(0), Y.max(0)
    ix = np.clip(((Y[:, 0] - lo[0]) / (hi[0] - lo[0]) * (w - 1)).round().astype(int), 0, w - 1)
    iy = np.clip(((hi[1] - Y[:, 1]) / (hi[1] - lo[1]) * (h - 1)).round().astype(int), 0, h - 1)
    cnt = np.zeros((h, w, 4))
    np.add.at(cnt, (iy, ix, y), 1)
    img = np.full((h, w, 3), -1.0)
    tot = cnt.sum(2)
    for r in range(h):
        for c in range(w):
            if tot[r, c]:
                col = np.array(COL[CL[ds][int(cnt[r, c].argmax())]], float)
                f = 0.55 + 0.45 * min(1, tot[r, c] / 6)  # sparse cells fade towards white
                img[r, c] = 255 - (255 - col) * f
    return img


def cell(top, bot):
    if top[0] < 0 and bot[0] < 0:
        return " "
    t = "\x1b[38;2;%d;%d;%dm" % tuple(top.astype(int)) if top[0] >= 0 else ""
    b = "\x1b[48;2;%d;%d;%dm" % tuple(bot.astype(int)) if bot[0] >= 0 else ""
    if top[0] < 0:  # only the lower half is filled
        return "\x1b[38;2;%d;%d;%dm▄\x1b[0m" % tuple(bot.astype(int))
    return f"{t}{b}▀\x1b[0m"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=52)
    ap.add_argument("--rows", type=int, default=26)
    a = ap.parse_args()
    S = json.load(open(f"{D}/summary.json"))
    w, h = a.width, 2 * a.rows
    for ds in ("CAMUS", "ACDC"):
        other = "ACDC" if ds == "CAMUS" else "CAMUS"
        names = ("random init", f"pretrained on {ds}", f"pretrained on {other}")
        imgs = []
        for n in names:
            z = np.load(f"{D}/{ds}_{n.replace(' ', '_')}.npz")
            imgs.append(raster(z["Y"], z["y"], ds, w, h))
        print(f"\n\x1b[1m{ds} test images ({'ultrasound' if ds == 'CAMUS' else 'MRI'})\x1b[0m   " +
              "   ".join("\x1b[38;2;%d;%d;%dm●\x1b[0m %s" % (COL[c] + (c,)) for c in CL[ds]))
        print("   ".join(f"{t + ' (' + str(round(S[ds]['panels'][n]['knn_acc'] * 100)) + '% kNN)':<{w}}"
                         for n, t in zip(names, ("random init", f"pretrained on {ds} (same)", f"pretrained on {other} (other)"))))
        for r in range(0, h, 2):
            print("   ".join("".join(cell(im[r, c], im[r + 1, c]) for c in range(w)) for im in imgs))
    print("\nt-SNE of frozen 512-d pixel features, 60 test images; kNN = 10 nearest neighbours in the full feature space, chance 25%.")


if __name__ == "__main__":
    main()
