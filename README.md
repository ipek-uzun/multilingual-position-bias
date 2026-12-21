# Multilingual position bias: is it just uncertainty?

When a model is unsure, it may fall back on a favourite answer slot. This project asks whether that
can explain why some languages look more position-biased than others (Global-MMLU: English, German, Swahili).

**RQ1.** Do language differences in position bias remain when questions are compared at similar confidence?
**RQ2.** How much of the accuracy gap between languages disappears when averaging over all four option rotations?

## Method in short
- Each question is asked four times with the options rotated one step each time, so every answer sits in every slot once.
  A model that follows the content has uniform slot choices; any deviation is position (or letter) bias.
- Only the probabilities of the letters A-D are saved. No text is generated.
- **Bias** = total variation distance (TVD) of the chosen-slot shares from 25% each.
- **Excess bias** = TVD minus the TVD expected from group size alone (see below). This is what RQ1 uses.
- **Confidence (primary, letter-free)** = margin between the best and second-best option score, where each option's
  text is scored by the model's mean token log-probability after the question, with no letters or slots involved.
  Because it does not use the A-D probabilities, it cannot be correlated with the bias measure by construction.
- Questions are split into low / medium / high confidence with the same cut-offs for all languages.
- **Significance:** bootstrap 95% CIs. By default whole MMLU *subjects* are resampled (questions of one subject are not
  independent), with all rotations and all languages together; `--cluster question` resamples single questions.
  The two primary estimates get bootstrap p-values with Holm correction, and **equivalence tests** (TOST: 90% CI inside
  a margin set in advance, `--margin-bias`, `--margin-acc`) are used to claim "no difference", e.g. for Indonesian.

## Pipeline
```bash
pip install -r requirements.txt
python tests/test_pipeline.py          # or: pytest tests   (offline, no GPU, no downloads)
python src/prepare_data.py --n 2000    # -> data/questions.jsonl  (en, de, sw; the committed file already exists)
bash slurm/submit_all.sh               # 2 models x (ABCD main run + DCBA control)
python src/analyze.py results/qwen_abcd.jsonl                 # RQ1 + RQ2, primary analysis
python src/analyze.py results/qwen_abcd.jsonl --subset standalone   # without "which of the following" questions
python src/analyze.py results/qwen_abcd.jsonl --sensitivity   # other confidence definitions / binning
python src/analyze.py results/qwen_abcd.jsonl --bins perlang  # terciles within each language
python src/letter_vs_position.py results/qwen_abcd.jsonl results/qwen_dcba.jsonl
# one curve for everything: bias vs accuracy over languages, models and degraded English
python src/pooled_curve.py --main results/qwen3b.jsonl results/qwen7b.jsonl \
    --degraded results/qwen3b_words_*.jsonl results/qwen3b_chars_*.jsonl --plot curve.png
python src/pooled_curve.py --main ... --degraded ... --curve loo     # leave-one-language-out reference
```
Optional: `src/run_degraded.py` + `src/induced_uncertainty.py` (English questions made harder on purpose, to
test whether English at a language's accuracy shows that language's bias). Put this in the appendix.
Degradation modes: `words` (drop words in the question), `chars` (garble letters in question and options) and
`both` (drop words in the question *and* the options; run with `--modes both`). Dropping even more words than
rate 0.95 barely helps: the median question is already down to one word, so accuracy plateaus at what the options alone
allow. `both` reaches lower accuracy. The files are named `<model>_<mode>_<rate>.jsonl`.

Questions: `--n 2000` gives 2000 questions per language; the brief suggests 500, so use `--limit 500`
for `run_model.py` if you want the smaller set (the first 500 ids). Questions are filtered so no option refers
to other options or letters ("all of the above", "A and C"), which would break under rotation.

## Why the analysis looks the way it does
| Choice | Reason |
|---|---|
| Excess bias (TVD minus a null) | TVD from counts is always above 0 and grows as groups shrink. Without correction, a language with fewer questions in a bin looks more biased from noise alone. The null randomly shifts each question's picks and keeps their pattern. |
| Letter-free confidence | Confidence from the same A-D probabilities that define the bias is partly circular. `--conf avg` / `--conf entropy` (the brief's definition) are available as sensitivity checks and are labelled as circular. |
| `--bins perlang` | Option log-probs depend on tokenisation (Swahili splits words into more tokens), so margins may not be comparable across languages. Within-language terciles do not need them to be. |
| Slot-prior correction (`acc/cal_original`, `acc/calibrated`) | Averaging four prompt variants helps in any language. Dividing probabilities by the model's mean probability per slot (label-free) removes a position prior without averaging. If this alone closes the gap, position prior explains it. |
| DCBA control | Reverses the labels so letter and slot are no longer tied. |
| Pooled curve (`pooled_curve.py`) | Avoids relying on the model's own confidence. Every condition is a point (accuracy, excess bias); a monotone curve is fitted through English and degraded English, and each other language gets a residual. About 0 = no more biased than uncertainty alone predicts at that accuracy. |
| Subject-clustered bootstrap, Holm, TOST | Questions of one subject are not independent; several tests were run; "no difference" needs an equivalence test, not just a non-significant CI. Choose the margins before looking at the results and justify them in the paper. |
| Primary estimates | `RQ1/excess_diff_within_bins` and `RQ2/gap_change_vs_single` (marked `*` in the output). Everything else is exploratory. |

Reading RQ1: within-bin differences near zero are consistent with uncertainty explaining the language differences.
Differences that remain mean something beyond this confidence measure is involved. For a null result, look at the
printed `half-width`: it is the smallest difference this sample can tell apart from zero.

## Limitations (draft text for the paper)
- With the standard ABCD labels, letter and position move together. The DCBA control separates them, but it is run
  with reversed labels only (on a 200-question subset), and other label schemes (1-4, a-d) are not tested. Reversed
  labels are unusual for the model and can themselves add bias (in our runs they shifted picks towards the last slot
  in several languages), so the control is only read for Swahili, where the third-slot preference stays when the letters change.
- Confidence is measured from option text likelihoods, not from the model's own answer. It is a proxy, and its scale may
  differ across languages (tokenisation). Results with other definitions are in the sensitivity table.
- The instruction "Reply with the letter of the correct answer only." is in English for every language.
- Translation quality differs across languages, and I did not separate culturally sensitive from culturally agnostic questions.
- The gold answer is not uniform in the data (D is most frequent), which affects only original-order accuracy.
- Only two small instruct models, one multiple-choice format, one benchmark. Many estimates are reported;
  only the two marked primary were fixed in advance.
- Bootstrap cut-offs for the confidence bins are held fixed across resamples.

## Ethics statement and AI-use disclosure
Fill in for the paper: data are the public Global-MMLU benchmark (check its licence and cite Singh et al., 2024); no personal
data; findings about language fairness should not be read as a claim about speakers. State how AI assistance was used
in writing code and text.

## Files
`src/prepare_data.py` build parallel questions · `src/run_model.py` rotations + option scores ·
`src/analyze.py` RQ1/RQ2 · `src/letter_vs_position.py` DCBA control · `src/degrade.py`, `run_degraded.py`,
`induced_uncertainty.py` induced uncertainty · `tests/` offline tests with simulated models · `slurm/` cluster jobs.
