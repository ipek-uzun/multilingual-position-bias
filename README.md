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
- **Significance:** bootstrap 95% CIs that resample whole questions, with all rotations and all languages together.
