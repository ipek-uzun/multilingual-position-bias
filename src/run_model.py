"""Per question: letter probabilities under 4 rotations, plus letter-free option scores."""
import argparse, json
from pathlib import Path
import torch

LETTERS = "ABCD"
NEUTRAL = "Answer:"  # fixed prompt for the unconditional option scores (used for PMI)

def rotate(options, shift):
    """Move every option `shift` slots to the right. Returns (shown, original_index_per_slot)."""
    order = [(slot - shift) % 4 for slot in range(4)]
    return [options[i] for i in order], order

def mc_prompt(question, shown, labels):
    lines = "\n".join(f"{l}. {o}" for l, o in zip(labels, shown))
    return f"{question}\n\n{lines}\n\nReply with the letter of the correct answer only."

def encode_chat(tok, text):
    s = tok.apply_chat_template([{"role": "user", "content": text}],
                                tokenize=False, add_generation_prompt=True)
    return tok(s, add_special_tokens=False)["input_ids"]

def letter_ids(tok):
    ids = [tok.encode(l, add_special_tokens=False) for l in LETTERS]
    if any(len(i) != 1 for i in ids):
        raise ValueError("A/B/C/D are not single tokens for this tokenizer")
    return [i[0] for i in ids]

@torch.inference_mode()
def logprobs(model, ids, start=0):
    """Log-probabilities for positions start..end only (saves memory)."""
    x = torch.tensor([ids], device=model.device)
    lp = model(input_ids=x).logits[0, start:].float().log_softmax(-1)
    if not torch.isfinite(lp).all():
        raise RuntimeError("Non-finite logits. Rerun with --dtype float32.")
    return lp

def slot_probs(model, tok, question, shown, labels, ids_by_letter):
    """Probability of the label printed in each slot, normalised over the 4 labels."""
    ids = encode_chat(tok, mc_prompt(question, shown, labels))
    lp = logprobs(model, ids, start=len(ids) - 1)[-1]
    p = torch.stack([lp[ids_by_letter[LETTERS.index(l)]] for l in labels]).exp()
    mass = p.sum().item()  # low mass = model wants to say something else
    return (p / p.sum()).tolist(), mass

def score_options(model, tok, prompt_ids, options):
    """Mean and summed token log-probability of each option text after the prompt."""
    mean, total = [], []
    for text in options:
        cont = tok(text, add_special_tokens=False)["input_ids"]
        lp = logprobs(model, prompt_ids + cont, start=len(prompt_ids) - 1)
        rows = torch.arange(len(cont), device=lp.device)
        token_lp = lp[rows, torch.tensor(cont, device=lp.device)].tolist()
        total.append(sum(token_lp))
        mean.append(sum(token_lp) / len(cont))
    return mean, total

def option_scores(model, tok, question, options):
    """Letter-free scores: no letters, no positions. unc_* is the same without the question (for PMI)."""
    mean, total = score_options(model, tok, encode_chat(tok, question), options)
    unc_mean, unc_sum = score_options(model, tok, encode_chat(tok, NEUTRAL), options)
    return {"score_mean": mean, "score_sum": total, "unc_mean": unc_mean, "unc_sum": unc_sum}

def _done(path):
    if not path.exists():  # resume after a killed job
        return set()
    return {(r["id"], r["lang"]) for r in map(json.loads, path.open(encoding="utf-8"))}

def run(model, tok, records, out_path, labels="ABCD", with_scores=True):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = _done(out_path)
    ids_by_letter = letter_ids(tok)
    with out_path.open("a", encoding="utf-8") as f:
        for n, r in enumerate(records, 1):
            if (r["id"], r["lang"]) in done:
                continue
            probs, mass = [], []
            for shift in range(4):
                shown, _ = rotate(r["options"], shift)
                p, m = slot_probs(model, tok, r["question"], shown, labels, ids_by_letter)
                probs.append(p)
                mass.append(m)
            row = {"id": r["id"], "lang": r["lang"], "gold": r["gold"],
                   "needs_options": r["needs_options"], "labels": labels,
                   "slot_probs": probs, "letter_mass": mass}
            if with_scores:
                row.update(option_scores(model, tok, r["question"], r["options"]))
            f.write(json.dumps(row) + "\n")
            f.flush()
            if n % 100 == 0:
                print(f"{n}/{len(records)}", flush=True)

def rescore(model, tok, records, src_path, out_path):
    """Add option scores (incl. the unconditional ones) to an existing results file."""
    by = {(r["id"], r["lang"]): r for r in records}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = _done(out_path)
    with out_path.open("a", encoding="utf-8") as f:
        for n, row in enumerate(map(json.loads, open(src_path, encoding="utf-8")), 1):
            key = (row["id"], row["lang"])
            if key in done:
                continue
            if key not in by:
                raise ValueError(f"{key} not in the data file: use the same prepare_data settings")
            row.update(option_scores(model, tok, by[key]["question"], by[key]["options"]))
            f.write(json.dumps(row) + "\n")
            f.flush()
            if n % 100 == 0:
                print(f"{n} rescored", flush=True)

def pick_dtype(name):
    if name != "auto":
        return getattr(torch, name)
    if torch.cuda.is_available():  # T4 (Colab) has no bfloat16 hardware
        return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    return torch.float32

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/questions.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", default="ABCD", choices=["ABCD", "DCBA"],
                    help="DCBA = control that separates letter bias from position bias")
    ap.add_argument("--limit", type=int, help="only the first N questions (per language)")
    ap.add_argument("--skip-scores", action="store_true",
                    help="skip the letter-free option scores (enough for the DCBA control)")
    ap.add_argument("--rescore", metavar="RESULTS",
                    help="add option scores to an existing results file instead of a new run")
    ap.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    records = [json.loads(l) for l in open(args.data, encoding="utf-8")]
    if args.limit and not args.rescore:
        keep = set(list(dict.fromkeys(r["id"] for r in records))[:args.limit])
        records = [r for r in records if r["id"] in keep]
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=pick_dtype(args.dtype))
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    if args.rescore:
        rescore(model, tok, records, args.rescore, args.out)
    else:
        run(model, tok, records, args.out, args.labels, with_scores=not args.skip_scores)

if __name__ == "__main__":
    main()
