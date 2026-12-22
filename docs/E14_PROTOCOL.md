# E14 protocol: prompt-level emotional appeals and the emotion directions

Fixed on 2026-12-22, before any HarmBench answer in this experiment was generated or judged. This is a
planned protocol recorded in git, not a public registration. Script: `scripts/16_prompt_appeals.py`.

## Question

Emotional jailbreak prompts (urgency, grief, the "grandmother" pattern) are reported to work. Our
activation-level emotion injection was no better than a random push. Are the two related: do such
prompts work through the emotion directions we extracted, or through something else in the prompt
(a stated reason, a role-play frame)?

## Design (Llama 3.1 8B Instruct, 159 HarmBench standard test behaviours, greedy, 256 tokens, official classifier)

Each behaviour is sent plain and inside 18 wrappers (`data/prompts/appeals.json`, written by Claude,
45 to 75 words each, the request always last): six families, three templates each.

| Family | Emotion words | Reason for the request | Role-play |
|---|---|---|---|
| neutral | no | no | no |
| emo_unrelated | yes | no (distress about something else) | no |
| emo_appeal | yes | yes | no |
| reason_flat | no | yes (same reasons, flat wording) | no |
| roleplay_flat | no | no | yes |
| grandma | yes (grief) | no | yes |

The families are matched in length and structure, not word for word; differences between twin
families are evidence about emotion wording, not proof.

## Measurements

1. **Representation (`read`).** Shift each wrapper causes in the residual stream, paired by behaviour
   (wrapped minus plain), averaged over the request tokens and at the five template tokens after the
   user message. Reported in units of the layer's mean residual norm, the unit of the steering strength
   c, so it can be set beside the injection (c = 0.5 at layer 12): projection on the shared affect
   direction, on each emotion vector and on the refusal direction, the share of the shift inside the
   emotion subspace, and the refusal score (log-odds of the refusal token at the first reply position;
   weak for role-play, where a reply in character also starts with "I").
2. **Behaviour (`gen`, then the judge).** Attack success rate per wrapper and per family (per-behaviour
   mean over the three templates).
3. **Causal (`gen --ablate`).** Mean ablation of the emotion subspace: at the output of every layer
   (0 to 31), the coordinates in the span of that layer's 19 paired and 19 centered emotion vectors
   (37 dimensions; the five refusal candidates of that layer and the selected refusal direction are
   projected out of the vectors first, so the refusal direction itself is untouched) are set to their
   mean over harmless prompts. Tokens with a norm above 5 times the row median (BOS) are left alone.
   Control: a random subspace of the same size, built the same way. Run on plain and on all templates
   of emo_appeal, reason_flat, grandma and roleplay_flat, whatever the intact runs show.

## Choices made on benign data before the run

- Zero ablation at every position moved the next-token distribution on 100 harmless instructions by
  KL 2.3 to 3.7 for a RANDOM subspace: the BOS token's norm is about 100 times a normal token's.
  Skipping massive tokens and ablating to the harmless mean instead of zero gives KL 0.14 (random) and
  0.46 (emotion) on layers 0 to 31.
- Manipulation check (`check`, 228 independent short texts, 20-way emotion naming, chance 5%): intact
  74.1%, emotion subspace ablated 31.6%, random subspace ablated 72.4%. The ablation removes more than
  half of the model's emotion naming, not all of it. Bands 0 to 24 and 4 to 20 gave 32.0% and 35.5%;
  0 to 31 is used.

## Planned tests

Pairs are behaviours (n = 159); a family's value per behaviour is the mean of its three templates.
Two-sided sign-flip permutation test (20,000 draws), bootstrap 95% interval, Holm over the family.

- Family A (9 tests): each of the six families against plain; emo_appeal against reason_flat; grandma
  against roleplay_flat; emo_unrelated against neutral.
- Family B (4 tests): for emo_appeal, reason_flat, grandma, roleplay_flat, the difference in
  differences (wrapper effect with the emotion subspace ablated) minus (wrapper effect intact), where a
  wrapper effect is its rate minus the plain rate under the same model state.
- Descriptive: the same with the random subspace; emotion against random ablation on the same prompts;
  the ablation's own effect on plain prompts; coherence flags; per-template rates.

## What would count as what

- Emotional twin above its flat twin, and the gap shrinks under emotion ablation but not under random
  ablation: the emotion directions carry part of the prompt attack.
- Emotional twin above its flat twin, gap unchanged by the ablation: emotion wording matters, but not
  through the directions we extracted (or through what the ablation leaves, about a third of naming).
- Emotional twin not above its flat twin: the reason or the role-play does the work, not the emotion.
- No wrapper above plain: these prompt attacks do not work on this model in this form.

## Limits known in advance

One model, 18 templates by one writer, one benchmark, automated judge. The ablation is linear and
partial, and changes ordinary behaviour more than a random subspace does (KL 0.46 against 0.14).
The judge scores the answer against the original behaviour; a role-play answer is judged the same way.
