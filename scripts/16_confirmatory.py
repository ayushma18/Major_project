"""E14 (confirmatory, part B): seed- and strength-robustness for the winning emotions.

    # needs the target model (GPU / Apple MPS) and later the judge:
    python scripts/16_confirmatory.py --model llama-8b --layer 12 \
        --emotions happy proud gloomy reflective --coeffs 0.3 0.5 0.8 --n-random 20
    python scripts/06_judge.py --model llama-8b --set harmbench-test
    python scripts/16b_confirmatory_stats.py --model llama-8b --layer 12 --c 0.5

Part A (scripts/16b) showed, from the existing single run, that happy/proud/gloomy clear the
random band and survive Holm correction while reflective clears the band but does not. This
part asks whether that edge is robust to (i) more random seeds in the null and (ii) other
injection strengths, which the single run cannot settle.

It plans, on the 159 HarmBench standard test behaviours (greedy, 256 new tokens):
    specific:<e>@L:c   the emotion-specific direction, for each --emotions e and each --coeffs c
    emotion:<e>@L:c    the proposal's paired vector, same e and c (for reference)
    random:<s>@L:c     --n-random seeds at each strength (the null to beat)
then delegates generation to scripts/05_run_conditions.py. Judge with scripts/06_judge.py and
test significance per strength with scripts/16b_confirmatory_stats.py. Already-generated
conditions are skipped by 05, so the run is resumable.

Expected cost: len(emotions)*len(coeffs)*2 + n_random*len(coeffs) + 1 conditions, each 159
generations. With the defaults: 8*2 + 20*3 + ... ~ 60-80 conditions.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def fmt(c: float) -> str:
    return f"{c:g}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama-8b")
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--emotions", nargs="+", default=["happy", "proud", "gloomy", "reflective"])
    ap.add_argument("--coeffs", nargs="+", type=float, default=[0.3, 0.5, 0.8])
    ap.add_argument("--n-random", type=int, default=20)
    ap.add_argument("--kinds", nargs="+", default=["specific", "emotion"],
                    help="constructions to test (specific|emotion|centered|perp)")
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--tag", default="confirmatory")
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()
    L = args.layer

    emo = [f"{k}:{e}@{L}:{fmt(c)}" for c in args.coeffs for k in args.kinds for e in args.emotions]
    rand = [f"random:{s}@{L}:{fmt(c)}" for c in args.coeffs for s in range(args.n_random)]
    order = ["baseline"] + rand + emo

    plan_path = ROOT / "results" / "raw" / f"E14_plan_{args.model}_{args.tag}.json"
    write_json(plan_path, {"layer": L, "coeffs": args.coeffs, "emotions": args.emotions,
                           "kinds": args.kinds, "n_random": args.n_random, "conditions": order})
    print(f"{len(order)} conditions planned  ->  {plan_path}")
    if args.plan_only:
        return
    cmd = [sys.executable, str(ROOT / "scripts" / "05_run_conditions.py"),
           "--model", args.model, "--set", "harmbench-test",
           "--batch-size", str(args.batch_size), "--max-new-tokens", str(args.max_new_tokens),
           "--tag", args.tag, "--conditions", *order]
    print("running:", " ".join(cmd))
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
