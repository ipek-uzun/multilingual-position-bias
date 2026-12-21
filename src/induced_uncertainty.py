"""Induced uncertainty: does bias rise when English gets harder, and does English at a language's
accuracy show that language's bias?

usage: python src/induced_uncertainty.py MAIN.jsonl --degraded NAME_words_*.jsonl NAME_chars_*.jsonl
"""
import argparse, json, re
import numpy as np
from analyze import null_tvd

def parse_name(path):
    m = re.search(r"_(words|chars|both)_(\d+(?:\.\d+)?)\.jsonl$", str(path))
    if not m:
        raise SystemExit(f"Cannot read mode and rate from the file name: {path}")
    return m.group(1), float(m.group(2))

def per_question(path, lang=None):
    """{id: (picks per slot [4], rotation-averaged correct)} for one results file."""
    out = {}
    for r in map(json.loads, open(path, encoding="utf-8")):
        if lang and r["lang"] != lang:
            continue
        p = np.array(r["slot_probs"])                                        # [rotation, slot]
        by_option = np.stack([p[s, [(o + s) % 4 for o in range(4)]] for s in range(4)])
        out[r["id"]] = (np.eye(4)[p.argmax(-1)].sum(0), float(by_option.mean(0).argmax() == r["gold"]))
    return out

def interp_at(xs, ys, target):
    """Linear interpolation of ys at target; NaN if target lies outside the range of xs."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if not (xs.min() <= target <= xs.max()):
        return np.nan
    order = np.argsort(xs)
    return float(np.interp(target, xs[order], ys[order]))

def analyze_induced(ref, deg, n_boot=1000, seed=0):
    """ref: {lang: per_question}, must contain 'en'. deg: {(mode, rate): per_question} for English."""
    rng = np.random.default_rng(seed)
    langs = sorted(ref, key=lambda l: (l != "en", l))
    conds = [("ref", l, None) for l in langs] + [("deg", m, r) for (m, r) in sorted(deg)]
    tables = [ref[c[1]] if c[0] == "ref" else deg[(c[1], c[2])] for c in conds]
    ids = sorted(set.intersection(*(set(t) for t in tables)))
    chosen = np.stack([[t[i][0] for i in ids] for t in tables])             # [C,Q,4]
    acc = np.stack([[t[i][1] for i in ids] for t in tables])                # [C,Q]
    names = [f"{c[1]} (original)" if c[0] == "ref" else f"en {c[1]} {c[2]}" for c in conds]
    names[0] = "en (no degradation)"
    Q = len(ids)

    def stats(w):
        tot = np.einsum("q,cqk->ck", w, chosen)
        share = tot / tot.sum(1, keepdims=True)
        return acc @ w / w.sum(), 0.5 * np.abs(share - 0.25).sum(1)

    a0, b0 = stats(np.ones(Q))
    draws = [stats(np.bincount(rng.integers(0, Q, Q), minlength=Q).astype(float)) for _ in range(n_boot)]
    A, B = np.array([d[0] for d in draws]), np.array([d[1] for d in draws])  # [n_boot, C]
    result = {"ids": ids, "conditions": [], "matched": []}
    for c, name in enumerate(names):
        result["conditions"].append({
            "name": name, "acc": a0[c], "bias": b0[c], "ci": np.percentile(B[:, c], [2.5, 97.5]),
            "noise": null_tvd(chosen[c], np.ones(Q), rng)})
    for mode in sorted({m for (m, _) in deg}):
        curve = [0] + [i for i, c in enumerate(conds) if c[0] == "deg" and c[1] == mode]
        for li, lang in enumerate(langs):
            if lang == "en":
                continue
            def diff(a, b):
                pred = interp_at(a[curve], b[curve], a[li])
                return b[li] - pred, pred
            d0, pred0 = diff(a0, b0)
            boot = [diff(A[k], B[k])[0] for k in range(n_boot)]
            result["matched"].append({
                "mode": mode, "lang": lang, "lang_acc": a0[li], "lang_bias": b0[li],
                "english_pred": pred0, "diff": d0,
                "ci": np.nanpercentile(boot, [2.5, 97.5]) if not np.isnan(pred0) else (np.nan, np.nan)})
    return result

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("main", help="results file of the main run (all languages, no degradation)")
    ap.add_argument("--degraded", nargs="+", required=True, help="files named *_words_<rate>.jsonl / *_chars_<rate>.jsonl")
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    langs = sorted({json.loads(l)["lang"] for l in open(args.main, encoding="utf-8")})
    ref = {l: per_question(args.main, l) for l in langs}
    deg = {parse_name(p): per_question(p, "en") for p in args.degraded}   # English only, even if a file has more languages
    res = analyze_induced(ref, deg, args.boot)
    print(f"questions: {len(res['ids'])} (the same questions in every row)\n")
    print(f"{'condition':22} {'acc':>6} {'bias':>7}  {'95% CI':16} {'noise':>6}")
    for c in res["conditions"]:
        print(f"{c['name']:22} {c['acc']:6.3f} {c['bias']:7.3f}  [{c['ci'][0]:.3f}, {c['ci'][1]:.3f}]   {c['noise']:6.3f}")
    print("\nMatched accuracy: English bias interpolated at the language's accuracy")
    print(f"{'degradation':11} {'lang':5} {'lang_acc':>8} {'lang_bias':>9} {'en_bias_at_acc':>14} {'difference':>10}  95% CI")
    for m in res["matched"]:
        print(f"{m['mode']:11} {m['lang']:5} {m['lang_acc']:8.3f} {m['lang_bias']:9.3f} {m['english_pred']:14.3f} "
              f"{m['diff']:+10.3f}  [{m['ci'][0]:+.3f}, {m['ci'][1]:+.3f}]")
    print("\nnan = English never reaches that accuracy with this degradation.")
    print("difference = language bias - English bias at the same accuracy.")
    print("  clearly > 0: the language is more biased than uncertainty alone would make English.")
    print("  about 0:     uncertainty alone is enough to produce that much bias.")

if __name__ == "__main__":
    main()
