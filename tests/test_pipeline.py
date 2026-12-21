"""Offline tests: simulated models with known behaviour, plus a tiny random transformer."""
import json, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from prepare_data import build, POSITIONAL
from run_model import rotate, run, rescore
from analyze import (load, analyze, compare_scores, make_bins, sensitivity, subjects_of, _weights,
                     holm, p_value, equivalence, _run)
from pooled_curve import fit_curve, predict, conditions, analyze_pooled
from induced_uncertainty import per_question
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

def test_known_behaviour(tmp_path):
    for behaviour, bias in (("first_slot", 0.75), ("perfect", 0.0)):
        simulate(tmp_path / f"{behaviour}.jsonl", behaviour)
        d = load(tmp_path / f"{behaviour}.jsonl")
        _, point, _, _ = analyze(d, n_boot=50)
        assert abs(point["bias/all/en"] - bias) < 1e-9, (behaviour, point["bias/all/en"])
        assert abs(point["RQ1/bias_diff_raw/sw-en"]) < 1e-9
        if behaviour == "perfect":
            assert point["acc/single/en"] == point["acc/averaged/en"] == 1.0
        else:
            assert abs(point["acc/single/en"] - 0.25) < 1e-9

def test_score_and_confidence_options(tmp_path):
    simulate(tmp_path / "first_slot.jsonl", "first_slot")
    for score in ("score_mean", "score_sum", "pmi_mean", "pmi_sum"):
        d = load(tmp_path / "first_slot.jsonl", score, "split")
        _, point, _, _ = analyze(d, n_boot=20)
        assert abs(point["bias/all/en"] - 0.75) < 1e-9      # split: rotations 1,3 are still all slot 0
    # letter-free confidence is a margin: gold at -x, others at -3 -> margin 3 - x
    d = load(tmp_path / "first_slot.jsonl")
    assert (d["conf"] > 0.09).all() and (d["conf"] < 2.95).all()
    assert d["score_correct"].mean() == 1.0
    rows = compare_scores(tmp_path / "first_slot.jsonl")
    assert len(rows) == 8 and all(r[2] == 1.0 for r in rows)

def test_letter_vs_position(tmp_path):
    for behaviour, letter_wins in (("letter", True), ("position", False)):
        simulate_labels(tmp_path / "a.jsonl", "ABCD", behaviour)
        simulate_labels(tmp_path / "b.jsonl", "DCBA", behaviour)
        r = compare(tmp_path / "a.jsonl", tmp_path / "b.jsonl", boot=50)["en"]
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

def test_tiny_model(tmp_path):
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
        out = paths[labels] = tmp_path / f"tiny_{labels}.jsonl"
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
    new = tmp_path / "tiny_rescored.jsonl"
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
    b = degrade_record(rec, "both", 0.8, 0)
    assert b["gold"] == 2 and len(b["options"]) == 4 and all(len(o.split()) >= 1 for o in b["options"])
    assert 1 <= len(b["question"].split()) < len(rec["question"].split()) and b == degrade_record(rec, "both", 0.8, 0)
    assert degrade_record(rec, "both", 0.0, 0)["options"] == rec["options"]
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

def test_induced(tmp_path):
    assert np.isnan(interp_at([0.2, 0.5], [0.3, 0.1], 0.9))
    assert abs(interp_at([0.5, 0.2], [0.1, 0.3], 0.35) - 0.2) < 1e-12
    assert parse_name("x/qwen3b_words_0.95.jsonl") == ("words", 0.95)
    # curve: bias = 1 - accuracy. en perfect (acc 1, bias 0); xx has acc 0.4375 and bias 0.5625.
    main, w1, w2 = tmp_path / "m.jsonl", tmp_path / "m_words_0.5.jsonl", tmp_path / "m_words_0.9.jsonl"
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

def simulate_noise(path, n=200, langs=("en", "sw"), seed=3):
    """No position bias at all: every rotation picks a random slot."""
    rng = np.random.default_rng(seed)
    with open(path, "w") as f:
        for q in range(n):
            gold = int(rng.integers(4))
            for lang in langs:
                probs = []
                for _ in range(4):
                    pick = int(rng.integers(4))
                    probs.append([0.97 if j == pick else 0.01 for j in range(4)])
                scores = [float(x) for x in rng.normal(size=4)]
                f.write(json.dumps({"id": q, "lang": lang, "gold": gold, "needs_options": q % 3 == 0,
                                    "slot_probs": probs, "letter_mass": [1] * 4, "score_mean": scores,
                                    "score_sum": scores, "unc_mean": [0.0] * 4, "unc_sum": [0.0] * 4}) + "\n")

def simulate_soft(path, n=200, seed=4):
    """Soft slot prior (0.5, .2, .2, .1). en also sees the content (gold x2), sw does not."""
    rng = np.random.default_rng(seed)
    prior = np.array([0.5, 0.2, 0.2, 0.1])
    with open(path, "w") as f:
        for q in range(n):
            gold = int(rng.integers(4))
            for lang, boost in (("en", 2.0), ("sw", 1.0)):
                probs = []
                for s in range(4):
                    p = prior.copy()
                    p[(gold + s) % 4] *= boost
                    probs.append((p / p.sum()).tolist())
                f.write(json.dumps({"id": q, "lang": lang, "gold": gold, "needs_options": False,
                                    "slot_probs": probs, "letter_mass": [1] * 4,
                                    "score_mean": [0.0] * 4, "score_sum": [0.0] * 4,
                                    "unc_mean": [0.0] * 4, "unc_sum": [0.0] * 4}) + "\n")

def test_null_correction(tmp_path):
    raw, exc = [], []
    for seed in range(10):                              # pure noise: average over several draws
        simulate_noise(tmp_path / "noise.jsonl", n=150, seed=seed)
        _, point, _, _ = analyze(load(tmp_path / "noise.jsonl"), n_boot=2)
        raw += [point["bias/all/en"], point["bias/all/sw"]]
        exc += [point["excess/all/en"], point["excess/all/sw"]]
    assert np.mean(raw) > 0.02                          # raw TVD of pure noise is clearly > 0 ...
    assert abs(np.mean(exc)) < 0.01                     # ... and the null removes it on average
    # a really biased model keeps its excess
    simulate(tmp_path / "fs.jsonl", "first_slot")
    _, p2, _, _ = analyze(load(tmp_path / "fs.jsonl"), n_boot=20)
    assert p2["excess/all/en"] > 0.65
    assert abs(p2["share/slot0/en"] - 1.0) < 1e-9 and abs(sum(p2[f"share/slot{j}/en"] for j in range(4)) - 1) < 1e-9

def test_bins_and_conf_options(tmp_path):
    simulate_noise(tmp_path / "noise.jsonl")
    for conf in ("letterfree", "split", "avg", "entropy"):
        d = load(tmp_path / "noise.jsonl", conf=conf)
        for mode in ("pooled", "perlang"):
            cuts, bins = make_bins(d["conf"], mode)
            assert bins.shape == d["conf"].shape
        _, bins = make_bins(d["conf"], "perlang")
        counts = np.array([[(bins[i] == b).sum() for b in range(3)] for i in range(len(bins))])
        assert counts.max() - counts.min() <= 2 or conf != "letterfree"   # saturated probabilities tie
    # scores are optional for the probability-based confidences
    rows = [json.loads(l) for l in open(tmp_path / "noise.jsonl")]
    with open(tmp_path / "noscores.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if "score" not in k and "unc" not in k}) + "\n")
    load(tmp_path / "noscores.jsonl", conf="avg")
    try:
        load(tmp_path / "noscores.jsonl", conf="letterfree")
        raise AssertionError("expected SystemExit")
    except SystemExit:
        pass
    assert len(sensitivity(tmp_path / "noise.jsonl", n_boot=10)) > 0

def test_standalone(tmp_path):
    simulate_noise(tmp_path / "noise.jsonl", n=30)
    assert len(load(tmp_path / "noise.jsonl")["ids"]) == 30
    d = load(tmp_path / "noise.jsonl", standalone=True)
    assert len(d["ids"]) == 20 and d["conf"].shape[1] == 20 and not d["needs_options"].any()

def test_slot_calibration(tmp_path):
    simulate_soft(tmp_path / "soft.jsonl")
    _, point, _, _ = analyze(load(tmp_path / "soft.jsonl"), n_boot=20)
    assert abs(point["acc/single/en"] - 0.25) < 1e-9      # prior beats the content in 3 of 4 rotations
    assert point["acc/averaged/en"] == 1.0                # averaging cancels the prior
    assert point["acc/cal_original/en"] > 0.95            # so does dividing by it, without averaging
    assert point["acc/calibrated/en"] > 0.95
    assert point["acc/cal_original/sw"] < 0.4             # no content in sw: nothing to recover
    assert point["RQ2/gap_calibrated/en-sw"] > 0.5

def test_subject_cluster(tmp_path):
    ids = [f"s{q % 5}/test/{q}" for q in range(50)]
    subj = subjects_of(ids)
    assert subj is not None and subj.max() == 4
    assert subjects_of(list(range(10))) is None and subjects_of(["a/x/1", "a/x/2"]) is None
    w = _weights(np.random.default_rng(0), 50, subj)
    assert all(len(set(w[subj == k])) == 1 for k in range(5))       # whole subjects share one weight
    # end to end: ids with subjects -> cluster bootstrap runs and reports the number of subjects
    simulate_noise(tmp_path / "n.jsonl", n=60)
    rows = [json.loads(l) for l in open(tmp_path / "n.jsonl")]
    with open(tmp_path / "subj.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps({**r, "id": f"s{r['id'] % 6}/test/{r['id']}"}) + "\n")
    d = load(tmp_path / "subj.jsonl")
    _, _, _, _, n_subj = _run(d, 20, 0, "pooled", "subject")
    assert n_subj == 6
    assert _run(d, 20, 0, "pooled", "question")[4] is None

def test_holm_and_equivalence():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": float("nan")})
    assert abs(adj["a"] - 0.03) < 1e-12 and abs(adj["c"] - 0.06) < 1e-12 and abs(adj["b"] - 0.06) < 1e-12
    assert "d" not in adj
    rng = np.random.default_rng(0)
    assert equivalence(rng.normal(0.0, 0.005, 2000), 0.0, 0.02)[0] == "equivalent"
    assert equivalence(rng.normal(0.1, 0.005, 2000), 0.1, 0.02)[0] == "different"
    assert equivalence(rng.normal(0.0, 0.05, 2000), 0.0, 0.02)[0] == "inconclusive"
    assert p_value(rng.normal(0.1, 0.01, 2000), 0.1) < 0.01
    assert p_value(rng.normal(0.0, 0.01, 2000), 0.0) > 0.5

def test_fit_curve():
    xs, ys = fit_curve([0.2, 0.4, 0.6, 0.8], [0.5, 0.1, 0.3, 0.0])      # 0.1 -> 0.3 violates "non-increasing"
    assert np.all(np.diff(ys) <= 1e-12) and abs(ys[1] - 0.2) < 1e-12 and abs(ys[2] - 0.2) < 1e-12
    assert abs(predict(xs, ys, 0.3) - 0.35) < 1e-12
    assert np.isnan(predict(xs, ys, 0.9)) and np.isnan(predict(xs, ys, 0.1))

def test_pooled(tmp_path):
    # same construction as test_induced: 'xx' lies exactly on the English degradation curve (bias = 1 - acc)
    main, w1, w2 = tmp_path / "m.jsonl", tmp_path / "m_words_0.5.jsonl", tmp_path / "m_words_0.9.jsonl"
    for f in (main, w1, w2):
        f.write_text("")
    sim_mix(main, "en", 20); sim_mix(main, "xx", 5); sim_mix(w1, "en", 10); sim_mix(w2, "en", 0)
    conds, tables = conditions([main], [w1, w2])
    assert [c["label"] for c in conds] == ["m en", "m xx", "m en words 0.5", "m en words 0.9"]
    res = analyze_pooled(conds, tables, "en", n_boot=30)
    xx = [r for r in res["rows"] if r["lang"] == "xx"][0]
    assert abs(xx["acc"] - 0.4375) < 1e-9 and abs(xx["resid"]) < 0.05
    # a degraded file that also holds other languages (older runs): only the English records may count
    mixed = tmp_path / "m_words_0.7.jsonl"
    sim_mix(mixed, "en", 10); sim_mix(mixed, "xx", 0)
    _, tabs = conditions([main], [mixed])
    assert abs(np.mean([v[1] for v in tabs[-1].values()]) - np.mean([v[1] for v in per_question(mixed, "en").values()])) < 1e-12
    assert len(tabs[-1]) == len(per_question(mixed, "en"))
    res2 = analyze_pooled(*conditions([main], [w1, w2]), "loo", n_boot=20)
    assert len(res2["rows"]) == 4
    # residuals directly: a language above / on / below the English curve (excess 0.7 at acc 0.25, 0.1 at acc 0.75)
    from pooled_curve import residuals
    conds = [{"lang": "en", "kind": "lang"}, {"lang": "en", "kind": "deg"}, {"lang": "en", "kind": "deg"},
             {"lang": "zz", "kind": "lang"}]
    acc = np.array([0.9, 0.25, 0.75, 0.5])
    for ex_zz, expected in ((0.55, +0.15), (0.4, 0.0), (0.2, -0.2)):
        ex = np.array([0.0, 0.7, 0.1, ex_zz])
        pred, r = residuals(conds, acc, ex, "en")[3]
        assert abs(pred - 0.4) < 1e-9 and abs(r - expected) < 1e-9
    assert np.isnan(residuals(conds, np.array([0.9, 0.25, 0.75, 0.2]), ex, "en")[3][0])   # outside the range

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        test_filter(); test_build(); test_known_behaviour(t); test_score_and_confidence_options(t)
        test_letter_vs_position(t); test_degrade(); test_induced(t); test_tiny_model(t)
        test_null_correction(t); test_bins_and_conf_options(t); test_standalone(t); test_slot_calibration(t)
        test_subject_cluster(t); test_holm_and_equivalence(); test_fit_curve(); test_pooled(t)
    print("all tests passed")
