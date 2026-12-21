"""Induced uncertainty: run the degraded English questions (model loaded once, many levels)."""
import argparse, json
from pathlib import Path
from degrade import MODES, degrade_record

DEFAULT_RATES = {"words": [0.5, 0.8, 0.95], "chars": [0.15, 0.3, 0.5], "both": [0.3, 0.5, 0.7]}

def load_records(path, lang, limit=None):
    recs = [r for r in map(json.loads, open(path, encoding="utf-8")) if r["lang"] == lang]
    return recs[:limit] if limit else recs

def preview(records, modes, rates_for, seed=0, n=3):
    lines = []
    for mode in modes:
        for rate in rates_for(mode):
            lines.append(f"--- {mode}, rate {rate} ---")
            for r in records[:n]:
                d = degrade_record(r, mode, rate, seed)
                lines.append("Q: " + d["question"][:300])
                if mode in ("chars", "both"):
                    lines.append("   options: " + " | ".join(o[:60] for o in d["options"]))
    return "\n".join(lines)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--name", help="prefix of the output files, e.g. qwen3b")
    ap.add_argument("--outdir")
    ap.add_argument("--data", default="data/questions.jsonl")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--modes", nargs="+", default=["words", "chars"], choices=MODES,
                    help="default: words chars; add 'both' to also drop words in the options")
    ap.add_argument("--rates", nargs="+", type=float, help="use these rates for every mode")
    ap.add_argument("--limit", type=int, help="only the first N questions")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    ap.add_argument("--preview", action="store_true", help="print examples of degraded questions and stop")
    args = ap.parse_args()
    rates_for = lambda mode: args.rates or DEFAULT_RATES[mode]
    records = load_records(args.data, args.lang, args.limit)
    if args.preview:
        print(preview(records, args.modes, rates_for, args.seed))
        return
    if not (args.model and args.name and args.outdir):
        ap.error("--model, --name and --outdir are required (unless --preview)")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
    from run_model import run, pick_dtype
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=pick_dtype(args.dtype))
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    for mode in args.modes:
        for rate in rates_for(mode):
            out = Path(args.outdir) / f"{args.name}_{mode}_{rate}.jsonl"
            print(f"{mode} {rate} -> {out}", flush=True)
            degraded = [degrade_record(r, mode, rate, args.seed) for r in records]
            run(model, tok, degraded, out, "ABCD", with_scores=False)   # resumable

if __name__ == "__main__":
    main()
