"""Degrade English questions to induce uncertainty (a controlled manipulation).

words: randomly drop a share of the words in the question text (options stay intact).
both:  drop words in the question AND in every option (each text keeps at least one word), so the
       answer cannot be recovered from intact options. Reaches lower accuracy than "words".
chars: replace a share of the letters with random letters, in the question AND the options
       (garbled text, a bit like reading a language one barely knows).
The gold answer never changes. The same seed gives the same degraded text.
"""
import random

MODES = ("words", "chars", "both")

def _rng(seed, mode, rate, qid):
    return random.Random(f"{seed}|{mode}|{rate}|{qid}")

def drop_words(text, rate, rng):
    words = text.split()
    if not words:
        return text
    kept = [w for w in words if rng.random() >= rate]
    return " ".join(kept or [rng.choice(words)])      # always keep at least one word

def corrupt_chars(text, rate, rng):
    out = []
    for ch in text:
        if ch.isascii() and ch.isalpha() and rng.random() < rate:
            base = "A" if ch.isupper() else "a"
            new = ch
            while new == ch:
                new = chr(ord(base) + rng.randrange(26))
            out.append(new)
        else:
            out.append(ch)
    return "".join(out)

def degrade_record(rec, mode, rate, seed=0):
    rng = _rng(seed, mode, rate, rec["id"])
    out = dict(rec)
    if mode == "words":
        out["question"] = drop_words(rec["question"], rate, rng)
    elif mode == "both":
        out["question"] = drop_words(rec["question"], rate, rng)
        out["options"] = [drop_words(o, rate, rng) for o in rec["options"]]
    elif mode == "chars":
        out["question"] = corrupt_chars(rec["question"], rate, rng)
        out["options"] = [corrupt_chars(o, rate, rng) for o in rec["options"]]
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return out
