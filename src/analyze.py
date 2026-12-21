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

CONFS = ("letterfree", "split", "avg", "entropy")
# Primary (pre-declared) estimates; everything else is exploratory.
PRIMARY = ("RQ1/excess_diff_within_bins", "RQ2/gap_change_vs_single")
ACC = ("original", "single", "averaged", "cal_original", "calibrated")

def unrotate(p):
    """[L,Q,rotation,slot] -> [L,Q,rotation,option]: probs[s, slot p] belongs to option (p - s) % 4."""
    return np.stack([p[:, :, s, [(o + s) % 4 for o in range(4)]] for s in range(4)], 2)

def load(path, score="score_mean", conf="letterfree", standalone=False):
    """Arrays indexed [language, question, ...], same question order for every language.

    conf="letterfree": confidence = margin between the best and second-best option score
                       (no letters or positions involved); bias uses all 4 rotations.
    conf="split":      confidence from rotations 0 and 2, bias from rotations 1 and 3 only.
    conf="avg":        the brief's definition: highest rotation-averaged probability.
    conf="entropy":    negative entropy of the rotation-averaged distribution.
                       avg/entropy use the same 4 rotations as the bias measure, so they are
                       partly circular (a sensitivity check, not the primary analysis).
    standalone:        drop questions that only make sense with the options visible.
    """
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    langs = sorted({r["lang"] for r in rows}, key=lambda l: (l != "en", l))
    by = {(r["lang"], r["id"]): r for r in rows}
    ids = sorted(i for i in {r["id"] for r in rows} if all((l, i) in by for l in langs))
    if standalone:
        ids = [i for i in ids if not by[langs[0], i]["needs_options"]]
    get = lambda k: np.array([[by[l, i][k] for i in ids] for l in langs])
    probs = get("slot_probs")                              # [L,Q,rotation,slot]
    gold = np.array([by[langs[0], i]["gold"] for i in ids])
    by_option = unrotate(probs)
    averaged = by_option.mean(2)                           # [L,Q,4]
    # Label-free slot-prior correction: divide by each language's mean probability per slot.
    prior = probs.mean((1, 2), keepdims=True)              # [L,1,1,slot]
    cal = probs / prior
    cal_by_option = unrotate(cal / cal.sum(-1, keepdims=True))
    try:
        scores = _scores(get, score)                       # [L,Q,4]
    except (KeyError, SystemExit):
        if conf == "letterfree":
            raise SystemExit("letterfree confidence needs option scores (and for PMI the "
                             "unconditional ones): run src/run_model.py, or --rescore")
        scores = None
    bias_rotations = [0, 1, 2, 3]
    if conf == "letterfree":
        top2 = np.sort(scores, -1)[..., -2:]
        confidence = top2[..., 1] - top2[..., 0]
    elif conf == "split":
        confidence, bias_rotations = by_option[:, :, [0, 2]].mean(2).max(-1), [1, 3]
    elif conf == "avg":
        confidence = averaged.max(-1)
    elif conf == "entropy":
        confidence = (averaged * np.log(averaged + 1e-12)).sum(-1)
    else:
        raise ValueError(conf)
    return {
        "langs": langs, "ids": ids, "conf": confidence,
        "chosen": np.eye(4)[probs[:, :, bias_rotations].argmax(-1)].sum(2),   # [L,Q,4] picks per slot
        "single": (by_option.argmax(-1) == gold[None, :, None]).mean(-1),
        "original": (by_option[:, :, 0].argmax(-1) == gold[None]).astype(float),
        "averaged": (averaged.argmax(-1) == gold[None]).astype(float),
        "cal_original": (cal_by_option[:, :, 0].argmax(-1) == gold[None]).astype(float),
        "calibrated": (cal_by_option.mean(2).argmax(-1) == gold[None]).astype(float),
        "score_correct": (scores.argmax(-1) == gold[None]).astype(float) if scores is not None
                         else np.full(confidence.shape, np.nan),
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

class Null:
    """Vectorised null_tvd that works with bootstrap weights (fixed random offsets, shared by all draws).

    TVD from counts is always > 0 and grows as the group gets smaller, so raw bias differences
    between languages are inflated for whichever language has fewer questions in a bin.
    excess = observed TVD - this null removes that size effect.
    """
    def __init__(self, chosen, rng, reps=50):
        L, Q, _ = chosen.shape
        self.rolled = np.stack([[np.roll(chosen[i], k, axis=1) for k in range(4)] for i in range(L)])
        self.onehot = np.eye(4)[rng.integers(0, 4, (reps, Q))]            # [reps,Q,4]

    def tvd(self, i, w):
        tot = np.einsum("q,rqk,kqj->rj", w, self.onehot, self.rolled[i], optimize=True)
        s = tot.sum(1, keepdims=True)
        if s.min() == 0:
            return np.nan
        return float((0.5 * np.abs(tot / s - 0.25).sum(1)).mean())

def make_bins(conf, mode="pooled"):
    """pooled: one set of cut-offs for all languages (the brief). perlang: terciles within each
    language, so every bin has the same n and confidence scales need not be comparable."""
    if mode == "pooled":
        cuts = np.quantile(conf, [1 / 3, 2 / 3])
        return cuts, np.digitize(conf, cuts)
    cuts = np.stack([np.quantile(c, [1 / 3, 2 / 3]) for c in conf])
    return cuts, np.stack([np.digitize(c, k) for c, k in zip(conf, cuts)])

def statistics(d, bins, w, null):
    """All estimates for one set of question weights (used for point estimate and bootstrap)."""
    out, langs = {}, d["langs"]
    for i, l in enumerate(langs):
        out[f"bias/all/{l}"] = tvd(d["chosen"][i], w)
        total = w @ d["chosen"][i]
        for j in range(4):                                  # share of picks per slot (= per letter in ABCD runs)
            out[f"share/slot{j}/{l}"] = total[j] / total.sum()
        out[f"excess/all/{l}"] = out[f"bias/all/{l}"] - null.tvd(i, w)
        for b in range(3):
            wb = w * (bins[i] == b)
            out[f"bias/bin{b}/{l}"] = tvd(d["chosen"][i], wb)
            out[f"excess/bin{b}/{l}"] = out[f"bias/bin{b}/{l}"] - null.tvd(i, wb)
        for m in ACC:
            out[f"acc/{m}/{l}"] = (w @ d[m][i]) / w.sum()
    ref = langs[0]
    pooled = np.array([sum((w * (bins[i] == b)).sum() for i in range(len(langs))) for b in range(3)])
    for l in langs[1:]:
        for kind, name in (("bias", "bias"), ("excess", "excess")):
            raw = out[f"{kind}/all/{l}"] - out[f"{kind}/all/{ref}"]
            diffs = np.array([out[f"{kind}/bin{b}/{l}"] - out[f"{kind}/bin{b}/{ref}"] for b in range(3)])
            ok = ~np.isnan(diffs)
            within = (diffs[ok] * pooled[ok]).sum() / pooled[ok].sum() if ok.any() else np.nan
            out[f"RQ1/{name}_diff_raw/{l}-{ref}"] = raw
            out[f"RQ1/{name}_diff_within_bins/{l}-{ref}"] = within
            out[f"RQ1/{name}_change/{l}-{ref}"] = within - raw
            for b in range(3):
                out[f"RQ1/{name}_diff_bin{b}/{l}-{ref}"] = diffs[b]
        gaps = {m: out[f"acc/{m}/{ref}"] - out[f"acc/{m}/{l}"] for m in ACC}
        for m, g in gaps.items():
            out[f"RQ2/gap_{m}/{ref}-{l}"] = g
        out[f"RQ2/gap_change_vs_original/{ref}-{l}"] = gaps["averaged"] - gaps["original"]
        out[f"RQ2/gap_change_vs_single/{ref}-{l}"] = gaps["averaged"] - gaps["single"]
        # control: what a label-free slot-prior correction alone does, without averaging
        out[f"RQ2/gap_change_calorig_vs_original/{ref}-{l}"] = gaps["cal_original"] - gaps["original"]
    return out

def subjects_of(ids):
    """MMLU ids look like 'subject/split/number'. Returns subject index per question, or None."""
    names = [str(i).split("/")[0] if "/" in str(i) else None for i in ids]
    if any(n is None for n in names) or len(set(names)) < 2:
        return None
    uniq = sorted(set(names))
    return np.array([uniq.index(n) for n in names])

def _weights(rng, n, subj):
    """Bootstrap weights per question: resample whole questions, or whole subjects (questions of one
    subject are not independent) when subj is given."""
    if subj is None:
        return np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
    k = subj.max() + 1
    return np.bincount(rng.integers(0, k, k), minlength=k).astype(float)[subj]

def _run(d, n_boot, seed, bin_mode, cluster):
    rng = np.random.default_rng(seed)
    n = len(d["ids"])
    subj = subjects_of(d["ids"]) if cluster == "subject" else None
    cuts, bins = make_bins(d["conf"], bin_mode)            # [L,Q]
    null = Null(d["chosen"], rng)
    point = statistics(d, bins, np.ones(n), null)
    boot = {k: [] for k in point}
    for _ in range(n_boot):                                # resample whole questions (or subjects), all languages together
        w = _weights(rng, n, subj)
        for k, v in statistics(d, bins, w, null).items():
            boot[k].append(v)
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
    boot = {k: np.array(v) for k, v in boot.items()}
    return cuts, point, boot, groups, (None if subj is None else int(subj.max() + 1))

def _pct(v, q):
    with warnings.catch_warnings():                        # empty bins give NaN, reported as such
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanpercentile(v, q) if not np.all(np.isnan(v)) else np.full(len(q), np.nan)

def analyze(d, n_boot=2000, seed=0, bin_mode="pooled", cluster="subject"):
    cuts, point, boot, groups, _ = _run(d, n_boot, seed, bin_mode, cluster)
    return cuts, point, {k: _pct(v, [2.5, 97.5]) for k, v in boot.items()}, groups

def p_value(v, point):
    """Two-sided bootstrap p-value for 'estimate = 0' (percentile method, +1 smoothing)."""
    v = v[~np.isnan(v)]
    if len(v) == 0 or np.isnan(point):
        return np.nan
    lo, hi = (v <= 0).sum(), (v >= 0).sum()
    return float(min(1.0, 2 * (min(lo, hi) + 1) / (len(v) + 1)))

def holm(pvals):
    """Holm-Bonferroni adjusted p-values for a dict {name: p}."""
    names = [k for k, p in pvals.items() if not np.isnan(p)]
    order = sorted(names, key=lambda k: pvals[k])
    adj, running = {}, 0.0
    for r, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - r) * pvals[k]))
        adj[k] = running
    return adj

def equivalence(v, point, margin):
    """TOST via the bootstrap: equivalent if the 90% CI lies inside (-margin, +margin).
    Returns (verdict, 90% CI). 'different' means the 95% CI excludes 0."""
    lo90, hi90 = _pct(v, [5, 95])
    lo95, hi95 = _pct(v, [2.5, 97.5])
    if np.isnan(point):
        return "n/a", (lo90, hi90)
    if -margin < lo90 and hi90 < margin:
        return "equivalent", (lo90, hi90)
    if lo95 > 0 or hi95 < 0:
        return "different", (lo90, hi90)
    return "inconclusive", (lo90, hi90)

def sensitivity(path, standalone=False, n_boot=500, cluster="subject"):
    """Primary RQ1 estimate under other confidence definitions / binning (all exploratory)."""
    configs = [("letterfree", "score_mean", "pooled"), ("letterfree", "score_mean", "perlang"),
               ("letterfree", "score_sum", "pooled"), ("letterfree", "pmi_mean", "pooled"),
               ("split", "score_mean", "pooled"), ("avg", "score_mean", "pooled"),
               ("entropy", "score_mean", "pooled")]
    rows = []
    for conf, score, mode in configs:
        try:
            d = load(path, score, conf, standalone)
        except SystemExit:
            continue
        _, point, ci, _ = analyze(d, n_boot, bin_mode=mode, cluster=cluster)
        for k in point:
            if k.startswith(("RQ1/excess_diff_raw", "RQ1/excess_diff_within_bins")):
                rows.append((f"{conf}/{score}/{mode}", k, point[k], *ci[k]))
    return rows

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
    ap.add_argument("--conf", default="letterfree", choices=CONFS,
                    help="how confidence is defined (see load); letterfree is the primary analysis")
    ap.add_argument("--bins", default="pooled", choices=["pooled", "perlang"],
                    help="pooled = same cut-offs for all languages; perlang = terciles within each language")
    ap.add_argument("--compare-scores", action="store_true",
                    help="only compare the letter-free scorers (use this to choose one on the pilot)")
    ap.add_argument("--sensitivity", action="store_true",
                    help="only print the RQ1 estimate under other confidence definitions and binnings")
    ap.add_argument("--subset", default="all", choices=["all", "standalone"],
                    help="standalone = drop 'which of the following' questions")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--cluster", default="subject", choices=["subject", "question"],
                    help="bootstrap unit: whole MMLU subjects (default; falls back to questions if ids "
                         "have no subject) or single questions")
    ap.add_argument("--margin-bias", type=float, default=0.02,
                    help="equivalence margin for excess-bias differences (set it BEFORE looking at results)")
    ap.add_argument("--margin-acc", type=float, default=0.03,
                    help="equivalence margin for accuracy-gap changes")
    args = ap.parse_args()

    if args.compare_scores:
        print(f"{'scorer':11} {'lang':4} {'acc':>6} {'bin0':>6} {'bin1':>6} {'bin2':>6}")
        for name, l, acc, *bins in compare_scores(args.results):
            print(f"{name:11} {l:4} {acc:6.3f} " + " ".join(f"{b:6.3f}" for b in bins))
        return
    if args.sensitivity:
        print("excess = observed bias minus the bias expected from group size alone")
        print("avg/entropy confidence share rotations with the bias measure (partly circular)\n")
        print(f"{'config (conf/score/bins)':36} {'estimate':42} value    95% CI")
        for cfg, k, v, lo, hi in sensitivity(args.results, args.subset == "standalone", min(args.boot, 500), args.cluster):
            print(f"{cfg:36} {k:42} {v:+.3f}  [{lo:+.3f}, {hi:+.3f}]")
        return

    d = load(args.results, args.score, args.conf, args.subset == "standalone")
    cuts, point, boot, groups, n_subj = _run(d, args.boot, 0, args.bins, args.cluster)
    ci = {k: _pct(v, [2.5, 97.5]) for k, v in boot.items()}

    print(f"scorer: {args.score}   confidence: {args.conf}   bins: {args.bins}   subset: {args.subset}")
    print(f"questions: {len(d['ids'])}   confidence cut-offs: {np.round(cuts, 3).tolist()}")
    print("bootstrap unit:", f"{n_subj} subjects (whole subjects resampled)" if n_subj else "questions")
    print("mean probability mass on A-D:", {l: round(float(m), 3) for l, m in zip(d["langs"], d["letter_mass"])})
    print("\nlang bin    n  scorer_acc  null_bias")
    for (l, b), g in groups.items():
        print(f"{l:4} {b:3} {g['n']:5}  {g['scorer_acc']:10.3f}  {g['null_bias']:9.3f}")
    print("\nbias = TVD of chosen-slot shares from uniform; excess = bias minus the size-only null.")
    print("* = primary estimate. half-width = smallest effect this sample can tell apart from 0.")
    print("\nSlot preference: share of all picks per answer slot (uniform = 0.25), 95% CI")
    for l in d["langs"]:
        cells = [f"{'ABCD'[j]} {point[f'share/slot{j}/{l}']:.2f} [{ci[f'share/slot{j}/{l}'][0]:.2f},{ci[f'share/slot{j}/{l}'][1]:.2f}]"
                 for j in range(4)]
        print(f"  {l:3}  " + "   ".join(cells))
    print(f"\n  {'estimate':54} value    95% CI             half-width")
    for k, v in point.items():
        if k.startswith("share/"):
            continue
        star = "*" if k.startswith(PRIMARY) else " "
        print(f"{star} {k:54} {v:+.3f}  [{ci[k][0]:+.3f}, {ci[k][1]:+.3f}]   {(ci[k][1] - ci[k][0]) / 2:.3f}")

    prim = [k for k in point if k.startswith(PRIMARY)]
    pv = {k: p_value(boot[k], point[k]) for k in prim}
    adj = holm(pv)
    print(f"\nPrimary tests (H0: difference = 0), Holm-adjusted over {len(adj)} tests")
    print(f"  {'estimate':54} value    p       p_holm")
    for k in prim:
        print(f"  {k:54} {point[k]:+.3f}  {pv[k]:.3f}   {adj.get(k, float('nan')):.3f}")
    print("\nEquivalence (TOST via bootstrap: 90% CI inside +-margin). Margins:",
          f"bias {args.margin_bias}, accuracy {args.margin_acc}")
    print(f"  {'estimate':54} value    90% CI              verdict")
    for k in prim:
        m = args.margin_bias if k.startswith("RQ1") else args.margin_acc
        verdict, (lo, hi) = equivalence(boot[k], point[k], m)
        print(f"  {k:54} {point[k]:+.3f}  [{lo:+.3f}, {hi:+.3f}]   {verdict}")
    print("  equivalent = no difference larger than the margin; different = 95% CI excludes 0;")
    print("  inconclusive = neither (the sample cannot decide).")

if __name__ == "__main__":
    main()
