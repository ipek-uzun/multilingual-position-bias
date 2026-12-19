"""RQ1 (position bias by language within confidence bins) and RQ2 (accuracy gap)."""
import argparse, json, warnings
import numpy as np

SCORES = ("score_mean", "pmi_mean", "score_sum", "pmi_sum")

def _scores(get, name):
    if name in ("score_mean", "score_sum"):
        return get(name)
    a, b = {"pmi_mean": ("score_mean", "unc_mean"), "pmi_sum": ("score_sum", "unc_sum")}[name]
    try:
        return get(a) - get(b)
    except KeyError:
        raise SystemExit("PMI scores need the unconditional scores: run src/run_model.py with --rescore")

def load(path, score="score_mean", conf="letterfree"):
    """Arrays indexed [language, question, ...], same question order for every language.

    conf="letterfree": confidence = margin between the best and second-best option score
                       (no letters or positions involved); bias uses all 4 rotations.
    conf="split":      confidence from rotations 0 and 2, bias from rotations 1 and 3 only.
    """
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    langs = sorted({r["lang"] for r in rows}, key=lambda l: (l != "en", l))
    by = {(r["lang"], r["id"]): r for r in rows}
    ids = sorted(i for i in {r["id"] for r in rows} if all((l, i) in by for l in langs))
    get = lambda k: np.array([[by[l, i][k] for i in ids] for l in langs])
    probs = get("slot_probs")                              # [L,Q,rotation,slot]
    gold = np.array([by[langs[0], i]["gold"] for i in ids])
    # probs[rotation s, slot p] belongs to original option (p - s) % 4
    by_option = np.stack([probs[:, :, s, [(o + s) % 4 for o in range(4)]] for s in range(4)], 2)
    averaged = by_option.mean(2)                           # [L,Q,4]
    scores = _scores(get, score)                           # [L,Q,4]
    top2 = np.sort(scores, -1)[..., -2:]
    if conf == "letterfree":
        confidence, bias_rotations = top2[..., 1] - top2[..., 0], [0, 1, 2, 3]
    else:
        confidence, bias_rotations = by_option[:, :, [0, 2]].mean(2).max(-1), [1, 3]
    return {
        "langs": langs, "ids": ids, "conf": confidence,
        "chosen": np.eye(4)[probs[:, :, bias_rotations].argmax(-1)].sum(2),   # [L,Q,4] picks per slot
        "single": (by_option.argmax(-1) == gold[None, :, None]).mean(-1),
        "original": (by_option[:, :, 0].argmax(-1) == gold[None]).astype(float),
        "averaged": (averaged.argmax(-1) == gold[None]).astype(float),
        "score_correct": (scores.argmax(-1) == gold[None]).astype(float),
        "needs_options": np.array([by[langs[0], i]["needs_options"] for i in ids]),
        "letter_mass": get("letter_mass").mean((1, 2)),
    }

def tvd(chosen, w):
    """Distance of chosen-slot shares from uniform. w = question weights."""
    total = w @ chosen
    if total.sum() == 0:
        return np.nan
    return 0.5 * np.abs(total / total.sum() - 0.25).sum()

def null_tvd(chosen, w, rng, reps=500):
    """TVD expected from group size alone: shift each question's picks by a random offset."""
    c = chosen[w > 0]
    if len(c) == 0:
        return np.nan
    rolled = np.stack([np.roll(c, k, axis=1) for k in range(4)])
    pick = rng.integers(0, 4, (reps, len(c)))
    return np.mean([tvd(rolled[k, np.arange(len(c))], np.ones(len(c))) for k in pick])

def statistics(d, bins, w):
    """All estimates for one set of question weights (used for point estimate and bootstrap)."""
    out, langs = {}, d["langs"]
    for i, l in enumerate(langs):
        out[f"bias/all/{l}"] = tvd(d["chosen"][i], w)
        for b in range(3):
            out[f"bias/bin{b}/{l}"] = tvd(d["chosen"][i], w * (bins[i] == b))
        for m in ("original", "single", "averaged"):
            out[f"acc/{m}/{l}"] = (w @ d[m][i]) / w.sum()
    ref = langs[0]
    pooled = np.array([sum((w * (bins[i] == b)).sum() for i in range(len(langs))) for b in range(3)])
    for l in langs[1:]:
        raw = out[f"bias/all/{l}"] - out[f"bias/all/{ref}"]
        diffs = np.array([out[f"bias/bin{b}/{l}"] - out[f"bias/bin{b}/{ref}"] for b in range(3)])
        ok = ~np.isnan(diffs)
        within = (diffs[ok] * pooled[ok]).sum() / pooled[ok].sum()
        out[f"RQ1/bias_diff_raw/{l}-{ref}"] = raw
        out[f"RQ1/bias_diff_within_bins/{l}-{ref}"] = within
        out[f"RQ1/change/{l}-{ref}"] = within - raw
        for b in range(3):
            out[f"RQ1/bias_diff_bin{b}/{l}-{ref}"] = diffs[b]
        gaps = {m: out[f"acc/{m}/{ref}"] - out[f"acc/{m}/{l}"] for m in ("original", "single", "averaged")}
        for m, g in gaps.items():
            out[f"RQ2/gap_{m}/{ref}-{l}"] = g
        out[f"RQ2/gap_change_vs_original/{ref}-{l}"] = gaps["averaged"] - gaps["original"]
        out[f"RQ2/gap_change_vs_single/{ref}-{l}"] = gaps["averaged"] - gaps["single"]
    return out

def analyze(d, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(d["ids"])
    cuts = np.quantile(d["conf"], [1 / 3, 2 / 3])          # same cut-offs for all languages
    bins = np.digitize(d["conf"], cuts)                    # [L,Q]
    point = statistics(d, bins, np.ones(n))
    boot = {k: [] for k in point}
    for _ in range(n_boot):                                # resample whole questions, all languages together
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        for k, v in statistics(d, bins, w).items():
            boot[k].append(v)
    with warnings.catch_warnings():                        # empty bins give NaN, reported as such
        warnings.simplefilter("ignore", RuntimeWarning)
        ci = {k: np.nanpercentile(v, [2.5, 97.5]) for k, v in boot.items()}
    groups = {}
    for i, l in enumerate(d["langs"]):
        for b in range(3):
            m = bins[i] == b
            groups[l, b] = {
                "n": int(m.sum()),
                "null_bias": null_tvd(d["chosen"][i], m.astype(float), rng),
                # sanity check: accuracy of the letter-free scorer should rise with the bin
                "scorer_acc": float(d["score_correct"][i][m].mean()) if m.any() else np.nan,
            }
    return cuts, point, ci, groups

def compare_scores(path):
    """Validate each letter-free scorer: does its accuracy rise with its own confidence?"""
    rows = []
    for name in SCORES:
        try:
            d = load(path, name)
        except SystemExit:
            continue
        bins = np.digitize(d["conf"], np.quantile(d["conf"], [1 / 3, 2 / 3]))
        for i, l in enumerate(d["langs"]):
            acc = d["score_correct"][i]
            per_bin = [acc[bins[i] == b].mean() if (bins[i] == b).any() else np.nan for b in range(3)]
            rows.append((name, l, acc.mean(), *per_bin))
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--score", default="score_mean", choices=SCORES)
    ap.add_argument("--conf", default="letterfree", choices=["letterfree", "split"],
                    help="split = confidence from rotations 0,2 and bias from rotations 1,3")
    ap.add_argument("--compare-scores", action="store_true",
                    help="only compare the letter-free scorers (use this to choose one on the pilot)")
    ap.add_argument("--subset", default="all", choices=["all", "standalone"],
                    help="standalone = drop 'which of the following' questions")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()

    if args.compare_scores:
        print(f"{'scorer':11} {'lang':4} {'acc':>6} {'bin0':>6} {'bin1':>6} {'bin2':>6}")
        for name, l, acc, *bins in compare_scores(args.results):
            print(f"{name:11} {l:4} {acc:6.3f} " + " ".join(f"{b:6.3f}" for b in bins))
        return

    d = load(args.results, args.score, args.conf)
    if args.subset == "standalone":
        keep = ~d["needs_options"]
        for k in ("conf", "chosen", "single", "original", "averaged", "score_correct"):
            d[k] = d[k][:, keep]
        d["ids"] = [i for i, k in zip(d["ids"], keep) if k]
    cuts, point, ci, groups = analyze(d, args.boot)

    print(f"scorer: {args.score}   confidence: {args.conf}")
    print(f"questions: {len(d['ids'])}   confidence cut-offs: {np.round(cuts, 3)}")
    print("mean probability mass on A-D:", {l: round(float(m), 3) for l, m in zip(d["langs"], d["letter_mass"])})
    print("\nlang bin    n  scorer_acc  null_bias")
    for (l, b), g in groups.items():
        print(f"{l:4} {b:3} {g['n']:5}  {g['scorer_acc']:10.3f}  {g['null_bias']:9.3f}")
    print(f"\n{'estimate':45} value    95% CI")
    for k, v in point.items():
        print(f"{k:45} {v:+.3f}  [{ci[k][0]:+.3f}, {ci[k][1]:+.3f}]")

if __name__ == "__main__":
    main()
