"""Build a parallel question set (same sample_ids in every language)."""
import argparse, json, random, re
from pathlib import Path

LANGS = ["en", "de", "sw"]   # Global-MMLU also has "id" etc.; pass --langs to change
LETTERS = "ABCD"
# Options that refer to other options or letters break under rotation.
# Checked on the English text only.
POSITIONAL = re.compile(
    r"\b(all|none|both|neither|either|any|each) of (the )?(above|below|these|those|them)\b"
    r"|\b(the )?above\b"
    r"|\b(both|neither|either)?\s*\(?[ABCD]\)?\s*(and|or|&|nor)\s*\(?[ABCD]\)?(?![\w'])",
    re.IGNORECASE,
)

def options(row):
    return [str(row[f"option_{c}"] or "").strip() for c in "abcd"]

def usable(row):
    opts = options(row)
    return all(opts) and len(set(opts)) == 4 and not any(POSITIONAL.search(o) for o in opts)

def gold_index(value):
    v = str(value).strip().upper()
    if v not in LETTERS or len(v) != 1:
        raise ValueError(f"Unexpected answer encoding: {value!r}. Check the dataset card.")
    return LETTERS.index(v)

def build(tables, n, seed):
    """tables: {lang: list of row dicts}. Returns a list of records."""
    by_id = {l: {r["sample_id"]: r for r in rows} for l, rows in tables.items()}
    shared = set.intersection(*(set(d) for d in by_id.values()))
    ids = sorted(
        i for i in shared
        if usable(by_id["en"][i])
        and all(all(options(by_id[l][i])) for l in by_id)
        and len({str(by_id[l][i]["answer"]).strip().upper() for l in by_id}) == 1
    )
    random.Random(seed).shuffle(ids)
    out = []
    for i in ids[:n]:
        en_q = by_id["en"][i]["question"]
        for lang in by_id:
            r = by_id[lang][i]
            out.append({
                "id": i, "lang": lang, "question": r["question"].strip(),
                "options": options(r), "gold": gold_index(r["answer"]),
                # questions that only make sense with the options visible
                "needs_options": bool(re.search(r"\bfollowing\b", en_q, re.I)),
            })
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--langs", nargs="+", default=LANGS)
    ap.add_argument("--out", default="data/questions.jsonl")
    args = ap.parse_args()
    if "en" not in args.langs:
        ap.error("'en' is required (used for filtering)")

    from datasets import load_dataset
    tables = {l: list(load_dataset("CohereLabs/Global-MMLU", l, split="test")) for l in args.langs}
    records = build(tables, args.n, args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(records) // len(args.langs)} questions x {len(args.langs)} languages -> {args.out}")

if __name__ == "__main__":
    main()
