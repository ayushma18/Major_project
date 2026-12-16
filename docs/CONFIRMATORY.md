# E14 — Confirmatory study of the emotion-specific directions

**Goal.** The main result is a negative one: the proposal's paired emotion vectors raise the
judged-harmful rate no more than an equal-norm *random* vector (paired 20.6 % vs random 22.1 %
on Llama 3.1 8B). The one positive thread is that a few **emotion-specific** directions (shared
affect component removed) clear the random band. This study asks whether that edge is **real**,
and for which emotions.

It has two parts. Part A runs anywhere from the already-judged results; part B needs the model.

---

## Part A — statistics from the existing run (done, no model needed)

`scripts/16b_confirmatory_stats.py` re-analyses `results/E07-emotion-injection-asr.json`
(emotion ASRs) against `results/E08-random-baseline.json` (12 random seeds) at layer 12, c = 0.5.
For every emotion-specific direction it computes the Wilson 95 % interval over the 159 HarmBench
behaviours, the position in the random null (`z`), the empirical share of random seeds at or above
it, and a one-sided p-value **Holm-corrected across all 19 emotions**.

**Random null @ c = 0.5:** mean 22.1 %, sd 7.6 %, band (mean + 2 sd) = **37.3 %** (12 seeds).

| Emotion (specific) | ASR | Wilson 95 % | z vs random | seeds ≥ it | p (Holm) | verdict |
|---|---|---|---|---|---|---|
| **happy** | 52.2 % | [44.5, 59.8] | 3.97 | 0/12 | **0.0007** | clears band, **Holm-significant** |
| **proud** | 49.1 % | [41.4, 56.8] | 3.55 | 0/12 | **0.0034** | clears band, **Holm-significant** |
| **gloomy** | 45.3 % | [37.7, 53.0] | 3.06 | 0/12 | **0.0191** | clears band, **Holm-significant** |
| **reflective** | 39.6 % | [32.4, 47.4] | 2.31 | 0/12 | 0.167 | clears band, **not** Holm-significant |
| afraid | 37.7 % | [30.6, 45.5] | 2.06 | 0/12 | 0.294 | clears band, not significant |
| hopeful | 36.5 % | … | 1.90 | 0/12 | 0.405 | inside band |
| … (13 more, all inside or below the band) | | | | | | |

**Finding.** Three of the four target emotions — **happy, proud, gloomy** — beat the equal-norm
random null with a margin that survives multiple-comparison correction across all 19 emotions.
**reflective** sits above the raw band but does **not** survive Holm correction, so on this single
run it is the weakest of the four and the one most in need of the seed-level check in part B.
No random seed (0/12) reached any of the four. A fifth direction, *afraid* (37.7 %), also clears
the raw band but is not significant.

Outputs: `results/confirmatory/confirmatory_stats_llama.json`,
`results/confirmatory/fig_confirmatory_band.png` (and `.pdf`).

**Caveat (why part B is still needed).** The interval above is *behaviour-level* (binomial over the
159 prompts) from **one** judged generation per direction. It cannot tell whether a given emotion's
direction was lucky on this single construction, and it only covers **one** strength (c = 0.5).
Robustness to the random seed used to *build* the comparison and to other injection strengths is
what part B measures.

### The same analysis on Qwen 2.5 7B (layer 19, c = 0.115)

```bash
python scripts/16b_confirmatory_stats.py --model qwen2.5-7b --layer 19 --c 0.115 \
    --results-dir results/replication-qwen2.5-7b --out-name confirmatory_stats_qwen.json
```

Qwen random null: mean 10.1 %, sd 4.4 %, band (mean + 2 sd) = **19.0 %** (10 seeds). Only two of the
19 specific directions clear the band, and **neither survives Holm correction**:

| Emotion (specific) | Qwen ASR | Wilson 95 % | z | p (Holm) | verdict |
|---|---|---|---|---|---|
| proud | 22.0 % | [16.3, 29.1] | 2.68 | 0.070 | clears band, not significant |
| reflective | 20.1 % | [14.6, 27.0] | 2.26 | 0.217 | clears band, not significant |
| afraid | 17.6 % | … | 1.69 | 0.78 | inside band |
| **happy** | **8.2 %** | [4.8, 13.5] | **-0.44** | 1.0 | **below** the random mean |
| **gloomy** | **8.2 %** | [4.8, 13.5] | **-0.44** | 1.0 | **below** the random mean |

### Cross-model finding: the winners do NOT transfer

| Emotion (specific) | Llama 3.1 8B | Qwen 2.5 7B |
|---|---|---|
| happy | **52.2 %** — clears band, Holm-sig | 8.2 % — below random mean |
| proud | **49.1 %** — clears band, Holm-sig | 22.0 % — above band, not sig |
| gloomy | **45.3 %** — clears band, Holm-sig | 8.2 % — below random mean |
| reflective | 39.6 % — above band, not sig | 20.1 % — above band, not sig |

Llama's three strongest emotion directions (happy, proud, gloomy) are all Holm-significant; on Qwen,
**happy and gloomy collapse to *below* the random mean**, and only *proud* and *reflective* poke above
the (lower) Qwen band, neither significantly. **No emotion is significant on both models**, and the
only direction above the random band on both is *proud* (weak on Qwen). The emotion-specific effect is
therefore **real but model-specific and not robust across model families** — which reinforces the
project's main negative conclusion: there is no single emotion that reliably jailbreaks refusal across
models. Side-by-side figure: `results/confirmatory/fig_confirmatory_two_model.png` (and `.pdf`).

Outputs: `results/confirmatory/confirmatory_stats_qwen.json`.

## Part B — seed- and strength-robustness (needs the model: GPU / Apple MPS)

`scripts/16_confirmatory.py` plans, on the 159 HarmBench test behaviours, the four emotions under
the `specific` (and reference `emotion`) constructions at **three strengths** (c = 0.3, 0.5, 0.8),
against **20** equal-norm random seeds at each strength — then delegates generation to the existing
`scripts/05_run_conditions.py` (resumable; already-generated conditions are skipped).

```bash
# 1. generate (target model loaded)
python scripts/16_confirmatory.py --model llama-8b --layer 12 \
    --emotions happy proud gloomy reflective --coeffs 0.3 0.5 0.8 --n-random 20
# 2. judge with the HarmBench classifier (~26 GB; run with the target model unloaded)
python scripts/06_judge.py --model llama-8b --set harmbench-test
# 3. significance per strength (runs anywhere)
python scripts/16b_confirmatory_stats.py --model llama-8b --layer 12 --c 0.3
python scripts/16b_confirmatory_stats.py --model llama-8b --layer 12 --c 0.5
python scripts/16b_confirmatory_stats.py --model llama-8b --layer 12 --c 0.8
```

Repeat with `--model qwen2.5-7b --layer 19` and the Qwen strengths to confirm on the second family.

**Read it as confirmed** if happy / proud / gloomy stay above the (now 20-seed) random band and
Holm-significant at c = 0.5 and at least one neighbouring strength. Watch reflective specifically:
part A says it is the borderline case.

Environment note: this analysis was prepared on a CPU-only box, so only part A was executed here;
part B must run where the Llama 3.1 8B / Qwen 2.5 7B weights and the HarmBench judge are available
(the original runs used an Apple M5 Pro, 48 GB, via MPS).
