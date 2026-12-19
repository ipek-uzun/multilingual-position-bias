"""Letter bias or position bias? Compare an ABCD run with a DCBA run of the same model.

If the preference sticks to a slot (e.g. the first one), it is position bias.
If it sticks to a letter (e.g. 'A', now shown last), it is letter (label) bias.
"""
import argparse, json
import numpy as np

def picks(path):
    """{lang: {id: picks per slot [4]}} and the labels shown in the slots."""
    out, labels = {}, None
    for r in map(json.loads, open(path, encoding="utf-8")):
        chosen = np.eye(4)[np.array(r["slot_probs"]).argmax(-1)].sum(0)   # over the 4 rotations
        out.setdefault(r["lang"], {})[r["id"]] = chosen
        labels = r["labels"]
    return out, labels

def dist(a, b):
    a, b = a.sum(0), b.sum(0)
    return 0.5 * np.abs(a / a.sum() - b / b.sum()).sum()

def to_letter_space(x, labels):
    y = np.zeros_like(x)
    y[:, ["ABCD".index(c) for c in labels]] = x
    return y

def compare(path_a, path_b, boot=1000, seed=0):
    pa, la = picks(path_a)
    pb, lb = picks(path_b)
    rng = np.random.default_rng(seed)
    res = {}
    for lang in sorted(set(pa) & set(pb)):
        ids = sorted(set(pa[lang]) & set(pb[lang]))
        A = np.array([pa[lang][i] for i in ids])
        B = np.array([pb[lang][i] for i in ids])
        LA, LB = to_letter_space(A, la), to_letter_space(B, lb)
        diff = lambda idx: dist(LA[idx], LB[idx]) - dist(A[idx], B[idx])
        allq = np.arange(len(ids))
        draws = [diff(rng.integers(0, len(ids), len(ids))) for _ in range(boot)]
        res[lang] = {
            "n": len(ids), "d_slot": dist(A, B), "d_letter": dist(LA, LB),
            "diff": diff(allq), "ci": np.percentile(draws, [2.5, 97.5]),
            "slot_share_abcd": A.sum(0) / A.sum(), "slot_share_dcba": B.sum(0) / B.sum(),
        }
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("abcd")
    ap.add_argument("dcba")
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    print("d_slot   = how much the shares per SLOT differ between the runs (small = position bias)")
    print("d_letter = how much the shares per LETTER differ between the runs (small = letter bias)")
    print("diff     = d_letter - d_slot  (> 0: position explains it better, < 0: letter does)\n")
    for lang, r in compare(args.abcd, args.dcba, args.boot).items():
        print(f"{lang}: n={r['n']}  d_slot={r['d_slot']:.3f}  d_letter={r['d_letter']:.3f}  "
              f"diff={r['diff']:+.3f}  95% CI [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]")
        print("   slot shares ABCD run:", np.round(r["slot_share_abcd"], 2),
              "  DCBA run:", np.round(r["slot_share_dcba"], 2))

if __name__ == "__main__":
    main()
