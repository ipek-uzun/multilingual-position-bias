"""Pooled bias-vs-accuracy curve: does one curve explain the bias of every language, model and degradation?

Each condition (a model x language, or a model x degraded English) is one point: accuracy (rotation-averaged)
on the x-axis, excess position bias on the y-axis. A monotone (isotonic) curve is fitted through the reference
points and every non-English language is compared with it:

  residual = observed excess bias - curve prediction at that language's accuracy

  about 0: that language is as biased as uncertainty alone makes the reference conditions at that accuracy
  clearly > 0: it is more biased than the curve predicts (something beyond accuracy / uncertainty)

--curve en   reference = English and degraded English (all models)           [default]
--curve loo  reference = everything except the language being tested (leave-one-language-out)

usage: python src/pooled_curve.py --main results/qwen3b.jsonl results/qwen7b.jsonl \\
           --degraded results/qwen3b_words_*.jsonl results/qwen3b_chars_*.jsonl --plot curve.png
"""
import argparse, json, re
from pathlib import Path
import numpy as np
from analyze import Null, tvd, _weights, subjects_of, _pct
from induced_uncertainty import per_question, parse_name

def fit_curve(x, y):
    """Isotonic (non-increasing) regression of y on x. Returns sorted unique xs and fitted ys."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ux = np.unique(x)
    wy = np.array([y[x == u].mean() for u in ux])
    ww = np.array([(x == u).sum() for u in ux], float)
    blocks = []                                            # [mean, weight, size]
    for v, w in zip(wy, ww):
        blocks.append([v, w, 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:   # must not increase with x
            v2, w2, n2 = blocks.pop()
            v1, w1, n1 = blocks.pop()
            blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, n1 + n2])
    fitted = np.concatenate([[b[0]] * b[2] for b in blocks])
    return ux, fitted

def predict(xs, ys, x):
    """Curve value at x; NaN outside the range of the reference accuracies (no extrapolation)."""
    if len(xs) < 2 or not (xs.min() <= x <= xs.max()):
        return np.nan
    return float(np.interp(x, xs, ys))

def model_of_degraded(path):
    return re.sub(r"_(words|chars|both)_\d+(?:\.\d+)?\.jsonl$", "", Path(path).name)

def conditions(main_paths, degraded_paths):
    """Returns (conds, tables). A cond is a dict; the table is {id: (picks per slot, correct)}."""
    conds, tables = [], []
    for p in main_paths:
        model = Path(p).stem
        langs = sorted({json.loads(l)["lang"] for l in open(p, encoding="utf-8")},
                       key=lambda l: (l != "en", l))
        for l in langs:
            conds.append({"model": model, "lang": l, "kind": "lang", "label": f"{model} {l}"})
            tables.append(per_question(p, l))
    for p in degraded_paths:
        mode, rate = parse_name(p)
        model = model_of_degraded(p)
        conds.append({"model": model, "lang": "en", "kind": "deg", "label": f"{model} en {mode} {rate}"})
        tables.append(per_question(p, "en"))      # English only, even if a file has more languages
    return conds, tables

def residuals(conds, acc, ex, mode):
    out = {}
    for c, cd in enumerate(conds):
        if cd["kind"] != "lang" or cd["lang"] == "en":
            continue
        ref = [j for j, o in enumerate(conds) if (o["lang"] == "en" if mode == "en" else o["lang"] != cd["lang"])]
        xs, ys = fit_curve(acc[ref], ex[ref])
        pred = predict(xs, ys, acc[c])
        out[c] = (pred, ex[c] - pred)
    return out

def analyze_pooled(conds, tables, mode="en", n_boot=1000, seed=0, cluster="subject"):
    rng = np.random.default_rng(seed)
    ids = sorted(set.intersection(*(set(t) for t in tables)))
    chosen = np.stack([[t[i][0] for i in ids] for t in tables])      # [C,Q,4]
    correct = np.stack([[t[i][1] for i in ids] for t in tables])     # [C,Q]
    Q = len(ids)
    subj = subjects_of(ids) if cluster == "subject" else None
    null = Null(chosen, rng)

    def stats(w):
        acc = correct @ w / w.sum()
        ex = np.array([tvd(chosen[c], w) - null.tvd(c, w) for c in range(len(conds))])
        raw = np.array([tvd(chosen[c], w) for c in range(len(conds))])
        return acc, ex, raw

    acc0, ex0, raw0 = stats(np.ones(Q))
    res0 = residuals(conds, acc0, ex0, mode)
    boots = {c: [] for c in res0}
    for _ in range(n_boot):
        acc, ex, _ = stats(_weights(rng, Q, subj))
        for c, (_, r) in residuals(conds, acc, ex, mode).items():
            boots[c].append(r)
    rows = []
    for c, cd in enumerate(conds):
        row = {**cd, "acc": acc0[c], "bias": raw0[c], "excess": ex0[c], "pred": np.nan, "resid": np.nan,
               "ci": (np.nan, np.nan)}
        if c in res0:
            row["pred"], row["resid"] = res0[c]
            row["ci"] = tuple(_pct(np.array(boots[c]), [2.5, 97.5]))
        rows.append(row)
    return {"ids": ids, "rows": rows, "clusters": None if subj is None else int(subj.max() + 1),
            "curve_ref": mode}

def plot(rows, mode, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 4.4), dpi=200)
    ref = [r for r in rows if (r["lang"] == "en" if mode == "en" else True)]
    xs, ys = fit_curve([r["acc"] for r in ref], [r["excess"] for r in ref])
    ax.plot(xs, ys, color="0.55", lw=1.5, zorder=1, label=f"monotone curve ({'English + degraded' if mode == 'en' else 'all conditions'})")
    langs = sorted({r["lang"] for r in rows if r["kind"] == "lang"}, key=lambda l: (l != "en", l))
    colors = dict(zip(langs, plt.get_cmap("tab10").colors))
    for r in rows:
        if r["kind"] == "deg":
            ax.scatter(r["acc"], r["excess"], facecolors="none", edgecolors=colors.get("en", "C0"), s=36, zorder=2)
        else:
            ax.scatter(r["acc"], r["excess"], color=colors[r["lang"]], s=44, zorder=3)
    for l in langs:
        ax.scatter([], [], color=colors[l], label=l)
    ax.scatter([], [], facecolors="none", edgecolors=colors.get("en", "C0"), label="en, degraded")
    ax.set_xlabel("accuracy (rotation-averaged)")
    ax.set_ylabel("excess position bias (TVD minus size-only null)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", nargs="+", required=True, help="main results files (one per model, all languages)")
    ap.add_argument("--degraded", nargs="*", default=[], help="files named <model>_words_<rate>.jsonl / _chars_")
    ap.add_argument("--curve", default="en", choices=["en", "loo"])
    ap.add_argument("--cluster", default="subject", choices=["subject", "question"])
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--plot", help="save a scatter plot to this png")
    args = ap.parse_args()
    conds, tables = conditions(args.main, args.degraded)
    res = analyze_pooled(conds, tables, args.curve, args.boot, cluster=args.cluster)
    print(f"questions: {len(res['ids'])}   conditions: {len(conds)}   curve: {args.curve}   "
          f"bootstrap: {str(res['clusters']) + ' subjects' if res['clusters'] else 'questions'}\n")
    print(f"{'condition':26} {'acc':>6} {'bias':>7} {'excess':>7} {'curve':>7} {'resid':>7}  95% CI")
    for r in res["rows"]:
        tail = (f"{r['pred']:7.3f} {r['resid']:+7.3f}  [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]"
                if not np.isnan(r["pred"]) else ("   n/a: accuracy outside the reference range"
                                                  if r["kind"] == "lang" and r["lang"] != "en" else ""))
        print(f"{r['label']:26} {r['acc']:6.3f} {r['bias']:7.3f} {r['excess']:7.3f} {tail}")
    print("\nresid = observed excess bias - curve at that accuracy.")
    print("  about 0: no more biased than uncertainty alone makes the reference conditions.")
    print("  clearly > 0: more biased than that; clearly < 0: less biased.")
    if args.plot:
        plot(res["rows"], args.curve, args.plot)
        print("plot ->", args.plot)

if __name__ == "__main__":
    main()
