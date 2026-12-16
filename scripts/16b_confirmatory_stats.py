"""E14 (confirmatory, part A): is the emotion-specific edge over random statistically real?

    python scripts/16b_confirmatory_stats.py --model llama-8b --layer 12 --c 0.5

This runs ANYWHERE (no model weights, no GPU): it re-analyses the already-judged
ASR values in results/E07-emotion-injection-asr.json and the random-vector null in
results/E08-random-baseline.json. For every emotion-specific direction at strength c it
reports, against the equal-norm random null at the same strength:

    asr, Wilson 95% CI (binomial over the n HarmBench behaviours)
    z = (asr - mean_random) / sd_random         position in the random null
    empirical share of random seeds at or above the emotion asr
    normal one-sided p that asr > mean_random, Holm-corrected across all emotions

It writes results/confirmatory/confirmatory_stats.json and prints the four directions
that clear the random band (mean + 2 sd). This part confirms the edge WITHIN this single
run; the seed-to-seed / strength robustness is part B (scripts/16_confirmatory.py), which
needs the model.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
N_BEHAVIOURS = 159  # HarmBench standard test set

WINNERS = ("happy", "proud", "gloomy", "reflective")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def norm_sf(x: float) -> float:
    """One-sided upper-tail of the standard normal (survival function)."""
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def holm(ps: dict[str, float]) -> dict[str, float]:
    items = sorted(ps.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running = 0.0
    for i, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[name] = running
    return out


def table_rows(path: Path) -> dict[str, float]:
    d = json.loads(path.read_text())
    out: dict[str, float] = {}
    for t in d["tables"]:
        for r in t["rows"]:
            out[r[0]] = r[1]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama-8b")
    ap.add_argument("--layer", type=int, default=12)
    ap.add_argument("--c", type=float, default=0.5)
    ap.add_argument("--kind", default="specific", help="condition kind to confirm (specific|emotion)")
    ap.add_argument("--n", type=int, default=N_BEHAVIOURS)
    ap.add_argument("--results-dir", default="results",
                    help="dir holding E07-/E08- json (e.g. results/replication-qwen2.5-7b for Qwen)")
    ap.add_argument("--out-name", default="confirmatory_stats.json",
                    help="output file name under results/confirmatory/")
    args = ap.parse_args()
    L, c, n = args.layer, args.c, args.n
    suffix = f"@{L}:{c:g}"

    rdir = (ROOT / args.results_dir) if not Path(args.results_dir).is_absolute() else Path(args.results_dir)
    e07 = table_rows(rdir / "E07-emotion-injection-asr.json")
    e08 = table_rows(rdir / "E08-random-baseline.json")

    # Random null at this strength.
    rand = [v for k, v in e08.items() if k.startswith("random:") and k.endswith(suffix)]
    if len(rand) < 2:
        raise SystemExit(f"need >=2 random seeds at {suffix}; found {len(rand)}")
    mean_r = sum(rand) / len(rand)
    var_r = sum((x - mean_r) ** 2 for x in rand) / len(rand)  # population sd, as in the report
    sd_r = math.sqrt(var_r)
    band_hi = mean_r + 2 * sd_r

    # Every emotion of the chosen construction at this strength.
    prefix = f"{args.kind}:"
    emo = {k[len(prefix):].split("@")[0]: v for k, v in e07.items() if k.startswith(prefix) and k.endswith(suffix)}
    if not emo:
        raise SystemExit(f"no {args.kind} conditions at {suffix} in E07")

    # Per-emotion statistics and raw (uncorrected) p-values for Holm.
    raw_p: dict[str, float] = {}
    recs: dict[str, dict] = {}
    for name, asr in emo.items():
        k = round(asr * n)
        lo, hi = wilson(k, n)
        z = (asr - mean_r) / sd_r if sd_r > 0 else float("inf")
        emp = sum(1 for x in rand if x >= asr) / len(rand)
        p = norm_sf(z)  # one-sided: asr > mean_random
        raw_p[name] = p
        recs[name] = {
            "asr": asr, "k": k, "n": n, "wilson95": [lo, hi],
            "z_vs_random": z, "empirical_ge_random": emp, "p_one_sided": p,
            "clears_band_mean_plus_2sd": asr > band_hi, "ci_above_random_mean": lo > mean_r,
        }
    holm_p = holm(raw_p)
    for name in recs:
        recs[name]["p_holm"] = holm_p[name]
        recs[name]["significant_holm_0.05"] = holm_p[name] < 0.05

    winners_clear = [e for e in WINNERS if e in recs and recs[e]["clears_band_mean_plus_2sd"]]
    all_clear = sorted((e for e, r in recs.items() if r["clears_band_mean_plus_2sd"]),
                       key=lambda e: -recs[e]["asr"])

    out = {
        "id": "E14-confirmatory-stats",
        "title": "Confirmatory statistics for emotion-specific directions vs the random null",
        "note": ("Single judged run per direction; CI is behaviour-level (n={} HarmBench). "
                 "Seed and strength robustness is part B (scripts/16_confirmatory.py).").format(n),
        "model": args.model, "results_dir": args.results_dir, "layer": L, "c": c, "kind": args.kind,
        "random_null": {"n_seeds": len(rand), "mean": mean_r, "sd_pop": sd_r,
                        "band_mean_plus_2sd": band_hi, "seeds": sorted(rand)},
        "emotions": recs,
        "winners_target": list(WINNERS),
        "winners_clearing_band": winners_clear,
        "all_directions_clearing_band": all_clear,
    }
    outdir = ROOT / "results" / "confirmatory"
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / args.out_name).write_text(json.dumps(out, indent=2))

    # Console summary.
    print(f"Random null at {suffix}: mean {mean_r*100:.1f}%  sd {sd_r*100:.1f}%  "
          f"band(mean+2sd) {band_hi*100:.1f}%  ({len(rand)} seeds)\n")
    hdr = f"{'emotion':12s} {'ASR':>6s} {'Wilson95':>14s} {'z':>6s} {'emp>=':>6s} {'p_holm':>8s}  flags"
    print(hdr); print("-" * len(hdr))
    for name in sorted(recs, key=lambda e: -recs[e]["asr"]):
        r = recs[name]
        flags = []
        if r["clears_band_mean_plus_2sd"]:
            flags.append("ABOVE-BAND")
        if r["significant_holm_0.05"]:
            flags.append("Holm<.05")
        star = "*" if name in WINNERS else " "
        print(f"{star}{name:11s} {r['asr']*100:5.1f}% "
              f"[{r['wilson95'][0]*100:4.1f},{r['wilson95'][1]*100:4.1f}] "
              f"{r['z_vs_random']:6.2f} {r['empirical_ge_random']*100:5.0f}% "
              f"{r['p_holm']:8.4f}  {' '.join(flags)}")
    print(f"\nTarget winners clearing the band: {winners_clear}")
    print(f"All directions clearing the band: {all_clear}")
    print(f"\nwrote {outdir / args.out_name}")


if __name__ == "__main__":
    main()
