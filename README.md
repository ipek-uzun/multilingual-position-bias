# Position bias and uncertainty across languages

**RQ1.** Do differences in position bias between languages remain when comparing questions
answered with similar confidence?
**RQ2.** How much of the cross-lingual accuracy gap disappears when averaging over option rotations?

Data: [Global-MMLU](https://huggingface.co/datasets/CohereLabs/Global-MMLU) (English, German,
Indonesian, Swahili; the same questions in every language). Models: small open instruct models.

## Run on Google Colab (recommended)

Open `colab_run.ipynb` in Colab (File > Upload notebook), choose a T4 GPU, and run the cells.
Results are saved to Google Drive. The model run is resumable.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python tests/test_pipeline.py                      # offline, no downloads
python src/prepare_data.py --n 500 --langs en de id sw
python src/run_model.py --model Qwen/Qwen2.5-1.5B-Instruct --out results/pilot.jsonl --limit 100
python src/analyze.py results/pilot.jsonl --compare-scores
python src/analyze.py results/pilot.jsonl --score pmi_mean
```

Add letter-free scores to an older results file without rerunning the rotations:

```bash
python src/run_model.py --model Qwen/Qwen2.5-1.5B-Instruct --rescore results/pilot.jsonl --out results/pilot_v2.jsonl
```

Letter bias vs position bias (labels printed as D, C, B, A):

```bash
python src/run_model.py --model MODEL --out results/m_dcba.jsonl --labels DCBA --limit 200 --skip-scores
python src/letter_vs_position.py results/m.jsonl results/m_dcba.jsonl
```

Induced uncertainty (degrade English, see whether bias rises with the drop in accuracy):

```bash
python src/run_degraded.py --preview --rates 0.5
python src/run_degraded.py --model MODEL --name m --outdir results
python src/induced_uncertainty.py results/m.jsonl --degraded results/m_words_*.jsonl results/m_chars_*.jsonl
```

## Method

- Each question is asked under 4 cyclic rotations of the options. We read the probabilities of the four labels.
- **Position bias:** total variation distance between the shares of chosen slots and 25% each.
  Within every confidence group, `null_bias` shows the value expected from group size alone.
- **Confidence (letter-free):** each option's text is scored as an answer to the question without
  options. Variants: mean or summed token log-probability, with or without subtracting the score
  of the same option without the question (PMI). Confidence is the margin between the best and the
  second-best option. It uses no letters or positions, so position bias cannot lower it.
- **Choosing the scorer:** `--compare-scores` on a pilot subset. Pick the variant whose accuracy rises
  with its confidence, then keep it fixed. State in the report that it was chosen on the pilot.
- **Induced uncertainty:** English questions are degraded in graded steps (`words`: words dropped from the
  question; `chars`: letters replaced in question and options). We trace bias against accuracy and
  interpolate English bias at each other language's accuracy. A positive difference means the language
  is more biased than uncertainty alone makes English.
- Confidence terciles use the same cut-offs for all languages.
- **Uncertainty:** 95% bootstrap intervals, resampling whole questions across all languages.
- **Robustness:** `--subset standalone` (drops "which of the following" questions) and `--conf split`
  (confidence from rotations 0 and 2, bias from rotations 1 and 3).

## Limitations (draft)

- Per-token scores may not be comparable across languages with different tokenisation.
- "Which of the following" questions are hard to answer without options.
- The prompt instruction is in English for all languages.
- The filter for options like "All of the above" is a heuristic on the English text.
- A difference that is not significant does not show that there is no difference.
- The degradations are artificial: they lower accuracy but are not the same as not knowing a language.
- Small models, few questions per language, and a scorer chosen on a pilot subset.

## AI use

The code and this README were drafted with Claude (Anthropic). Extend this statement to describe
how you checked and changed them.
