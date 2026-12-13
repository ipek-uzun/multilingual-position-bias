"""For each question: letter probabilities under 4 rotations, plus letter-free option scores."""
import argparse, json
from pathlib import Path
import torch

LETTERS = "ABCD"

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
def logprobs(model, ids):
    x = torch.tensor([ids], device=model.device)
    return model(input_ids=x).logits[0].float().log_softmax(-1)

def slot_probs(model, tok, question, shown, labels, ids_by_letter):
    """Probability of the label printed in each slot, normalised over the 4 labels."""
    lp = logprobs(model, encode_chat(tok, mc_prompt(question, shown, labels)))[-1]
    p = torch.stack([lp[ids_by_letter[LETTERS.index(l)]] for l in labels]).exp()
    mass = p.sum().item()  # low mass = model wants to say something else
    return (p / p.sum()).tolist(), mass

def option_scores(model, tok, question, options):
    """Score each option as a free-text answer: no letters, no positions."""
    prompt = encode_chat(tok, question)
    mean, total = [], []
    for text in options:
        cont = tok(text, add_special_tokens=False)["input_ids"]
        lp = logprobs(model, prompt + cont)
        token_lp = [lp[len(prompt) - 1 + k, t].item() for k, t in enumerate(cont)]
        total.append(sum(token_lp))
        mean.append(sum(token_lp) / len(token_lp))
    return mean, total

def run(model, tok, records, out_path, labels="ABCD"):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():  # resume after a killed job
        done = {(r["id"], r["lang"]) for r in map(json.loads, out_path.open(encoding="utf-8"))}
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
            mean, total = option_scores(model, tok, r["question"], r["options"])
            f.write(json.dumps({
                "id": r["id"], "lang": r["lang"], "gold": r["gold"],
                "needs_options": r["needs_options"], "labels": labels,
                "slot_probs": probs, "letter_mass": mass,
                "score_mean": mean, "score_sum": total,
            }) + "\n")
            f.flush()
            if n % 100 == 0:
                print(f"{n}/{len(records)}", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/questions.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", default="ABCD", choices=["ABCD", "DCBA"],
                    help="DCBA = control that separates letter bias from position bias")
    ap.add_argument("--limit", type=int, help="pilot: only the first N questions (per language)")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    records = [json.loads(l) for l in open(args.data, encoding="utf-8")]
    if args.limit:
        keep = set(list(dict.fromkeys(r["id"] for r in records))[:args.limit])
        records = [r for r in records if r["id"] in keep]
    tok = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    run(model, tok, records, args.out, args.labels)

if __name__ == "__main__":
    main()
