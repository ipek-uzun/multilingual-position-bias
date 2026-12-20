"""Offline tests: simulated models with known behaviour, plus a tiny random transformer."""
import json, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from prepare_data import build, POSITIONAL
from run_model import rotate, run, rescore
from analyze import load, analyze, compare_scores
from letter_vs_position import compare
from degrade import degrade_record, drop_words, corrupt_chars
import random
from run_degraded import preview
from induced_uncertainty import analyze_induced, per_question, interp_at, parse_name

def simulate(path, behaviour, n=60):
    rng = np.random.default_rng(1)
    with open(path, "w") as f:
        for q in range(n):
            gold = int(rng.integers(4))
            for lang in ("en", "sw"):
                probs = []
                for s in range(4):
                    _, order = rotate(list("wxyz"), s)
                    p = [0.01] * 4
                    p[0 if behaviour == "first_slot" else order.index(gold)] = 0.97
                    probs.append(p)
                scores = [-3.0] * 4
                scores[gold] = -float(rng.uniform(0.1, 2.9))
                f.write(json.dumps({"id": q, "lang": lang, "gold": gold, "needs_options": False,
                                    "slot_probs": probs, "letter_mass": [1] * 4,
                                    "score_mean": scores, "score_sum": scores,
                                    "unc_mean": [0.0] * 4, "unc_sum": [0.0] * 4}) + "\n")

def simulate_labels(path, labels, behaviour, n=20):
    """behaviour: 'letter' always picks the letter A, 'position' always picks the first slot."""
    with open(path, "w") as f:
        for q in range(n):
            slot = labels.index("A") if behaviour == "letter" else 0
            p = [[0.01] * 4 for _ in range(4)]
            for row in p:
                row[slot] = 0.97
            for lang in ("en", "sw"):
                f.write(json.dumps({"id": q, "lang": lang, "labels": labels, "slot_probs": p}) + "\n")

def test_known_behaviour(tmp):
    for behaviour, bias in (("first_slot", 0.75), ("perfect", 0.0)):
        simulate(tmp / f"{behaviour}.jsonl", behaviour)
        d = load(tmp / f"{behaviour}.jsonl")
        _, point, _, _ = analyze(d, n_boot=50)
        assert abs(point["bias/all/en"] - bias) < 1e-9, (behaviour, point["bias/all/en"])
        assert abs(point["RQ1/bias_diff_raw/sw-en"]) < 1e-9
        if behaviour == "perfect":
            assert point["acc/single/en"] == point["acc/averaged/en"] == 1.0
        else:
            assert abs(point["acc/single/en"] - 0.25) < 1e-9

def test_score_and_confidence_options(tmp):
    simulate(tmp / "first_slot.jsonl", "first_slot")
    for score in ("score_mean", "score_sum", "pmi_mean", "pmi_sum"):
        d = load(tmp / "first_slot.jsonl", score, "split")
        _, point, _, _ = analyze(d, n_boot=20)
        assert abs(point["bias/all/en"] - 0.75) < 1e-9      # split: rotations 1,3 are still all slot 0
    # letter-free confidence is a margin: gold at -x, others at -3 -> margin 3 - x
    d = load(tmp / "first_slot.jsonl")
    assert (d["conf"] > 0.09).all() and (d["conf"] < 2.95).all()
    assert d["score_correct"].mean() == 1.0
    rows = compare_scores(tmp / "first_slot.jsonl")
    assert len(rows) == 8 and all(r[2] == 1.0 for r in rows)

def test_letter_vs_position(tmp):
    for behaviour, letter_wins in (("letter", True), ("position", False)):
        simulate_labels(tmp / "a.jsonl", "ABCD", behaviour)
        simulate_labels(tmp / "b.jsonl", "DCBA", behaviour)
        r = compare(tmp / "a.jsonl", tmp / "b.jsonl", boot=50)["en"]
        if letter_wins:
            assert r["d_letter"] < 1e-9 and r["d_slot"] > 0.9 and r["diff"] < 0
        else:
            assert r["d_slot"] < 1e-9 and r["d_letter"] > 0.9 and r["diff"] > 0

def test_filter():
    for bad in ["All of the above", "None of these", "Both A and B", "A and C", "neither (B) nor (C)"]:
        assert POSITIONAL.search(bad), bad
    for ok in ["Vitamin A deficiency", "a car", "Paris and Rome", "DNA or RNA"]:
        assert not POSITIONAL.search(ok), ok

def test_build():
    row = dict(sample_id="x/1", question="Capital of France?", option_a="Paris", option_b="Rome",
               option_c="Oslo", option_d="Bern", answer="A")
    out = build({"en": [row], "de": [row], "sw": [row]}, n=10, seed=0)
    assert len(out) == 3 and out[0]["gold"] == 0

def test_tiny_model(tmp):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    raw = Tokenizer(models.BPE(unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    raw.train_from_iterator(["A B C D Paris Rome Oslo Bern capital? Answer:"], trainers.BpeTrainer(
        vocab_size=300, special_tokens=["<unk>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="<unk>")
    tok.chat_template = "{% for m in messages %}U: {{ m['content'] }}\nA: {% endfor %}"
    model = LlamaForCausalLM(LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64,
                             num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2)).eval()
    recs = [{"id": i, "lang": l, "question": "capital?", "options": ["Paris", "Rome", "Oslo", "Bern"],
             "gold": 0, "needs_options": False} for i in range(3) for l in ("en", "sw")]
    paths = {}
    for labels in ("ABCD", "DCBA"):
        out = paths[labels] = tmp / f"tiny_{labels}.jsonl"
        with_scores = labels == "ABCD"
        run(model, tok, recs[:2], out, labels, with_scores)
        run(model, tok, recs, out, labels, with_scores)          # resume: no duplicates
        assert len(out.read_text().splitlines()) == 6
        if with_scores:
            d = load(out)
            assert d["chosen"].shape == (2, 3, 4) and np.allclose(d["chosen"].sum(-1), 4)
            analyze(d, n_boot=20)
            assert len(compare_scores(out)) == 8
        else:
            assert "score_mean" not in json.loads(out.read_text().splitlines()[0])
    compare(paths["ABCD"], paths["DCBA"], boot=20)
    # rescore: the DCBA file has no scores, so add them and use PMI
    new = tmp / "tiny_rescored.jsonl"
    rescore(model, tok, recs, paths["DCBA"], new)
    assert len(new.read_text().splitlines()) == 6
    analyze(load(new, "pmi_mean"), n_boot=20)

def test_degrade():
    rec = {"id": "q1", "lang": "en", "gold": 2, "needs_options": False,
           "question": "Which of the following is the capital of France and why is it so?",
           "options": ["Paris, France", "Rome", "Oslo", "Bern"]}
    a, b = degrade_record(rec, "words", 0.5, 0), degrade_record(rec, "words", 0.5, 0)
    assert a == b                                              # deterministic
    assert a["options"] == rec["options"] and a["gold"] == 2   # options and gold untouched
    assert 1 <= len(a["question"].split()) < len(rec["question"].split())
    assert degrade_record(rec, "words", 0.0, 0)["question"] == rec["question"]
    assert len(drop_words("a b c", 1.0, random.Random(1)).split()) == 1   # keeps one word
    c = degrade_record(rec, "chars", 1.0, 0)
    assert c["question"] != rec["question"] and len(c["question"]) == len(rec["question"])
    assert all(x == y for x, y in zip(c["question"], rec["question"]) if not x.isalpha())
    assert all(x != y for x, y in zip(c["question"], rec["question"]) if y.isalpha())
    assert degrade_record(rec, "chars", 0.0, 0)["options"] == rec["options"]
    assert "words" in preview([rec], ["words", "chars"], lambda m: [0.5])

def sim_mix(path, lang, n_perfect_blocks, n=80):
    """Blocks of 4 questions (gold 0..3). Perfect blocks follow the content; the others always pick slot 0."""
    with open(path, "a") as f:
        for q in range(n):
            gold, perfect = q % 4, (q // 4) < n_perfect_blocks
            probs = []
            for s in range(4):
                _, order = rotate(list("wxyz"), s)
                p = [0.01] * 4
                p[order.index(gold) if perfect else 0] = 0.97 if perfect else 0.97 - 0.001 * s
                probs.append(p)
            f.write(json.dumps({"id": q, "lang": lang, "gold": gold, "slot_probs": probs}) + "\n")

def test_induced(tmp):
    assert np.isnan(interp_at([0.2, 0.5], [0.3, 0.1], 0.9))
    assert abs(interp_at([0.5, 0.2], [0.1, 0.3], 0.35) - 0.2) < 1e-12
    assert parse_name("x/qwen3b_words_0.95.jsonl") == ("words", 0.95)
    # curve: bias = 1 - accuracy. en perfect (acc 1, bias 0); xx has acc 0.4375 and bias 0.5625.
    main, w1, w2 = tmp / "m.jsonl", tmp / "m_words_0.5.jsonl", tmp / "m_words_0.9.jsonl"
    for f in (main, w1, w2):
        f.write_text("")
    sim_mix(main, "en", 20); sim_mix(main, "xx", 5)
    sim_mix(w1, "en", 10); sim_mix(w2, "en", 0)
    ref = {l: per_question(main, l) for l in ("en", "xx")}
    deg = {("words", 0.5): per_question(w1), ("words", 0.9): per_question(w2)}
    res = analyze_induced(ref, deg, n_boot=50)
    by = {c["name"]: c for c in res["conditions"]}
    assert abs(by["en (no degradation)"]["bias"]) < 1e-12 and by["en (no degradation)"]["acc"] == 1.0
    assert abs(by["en words 0.5"]["acc"] - 0.625) < 1e-12 and abs(by["en words 0.5"]["bias"] - 0.375) < 1e-12
    assert abs(by["en words 0.9"]["bias"] - 0.75) < 1e-12
    m = res["matched"][0]
    assert m["lang"] == "xx" and abs(m["lang_bias"] - 0.5625) < 1e-12
    assert abs(m["english_pred"] - 0.5625) < 1e-12 and abs(m["diff"]) < 1e-12   # same curve -> no difference

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        test_filter(); test_build(); test_known_behaviour(t); test_score_and_confidence_options(t)
        test_letter_vs_position(t); test_degrade(); test_induced(t); test_tiny_model(t)
    print("all tests passed")
