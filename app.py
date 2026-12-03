"""Hidden-state steering demo.

Ask the model a question, change one vector inside it, and see how the answer
changes, with a meter that scores each answer on the chosen concept.

    .venv/bin/python app.py                       # dev model, runs on a laptop CPU
    .venv/bin/python app.py --model meta-llama/Llama-3.1-8B-Instruct --load-in-4bit --share   # Colab GPU
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone

import gradio as gr
import pandas as pd
import torch

from src.config import DEFAULT_SYSTEM_PROMPT, DEV_MODEL_ID, OUTPUTS_DIR
from src.model_loader import detect_device, load_model_and_tokenizer
from src.steering import (
    PRESETS,
    ConceptMeter,
    compare,
    compute_direction,
    random_direction,
    strength_sweep,
    word_diff,
)

logging.basicConfig(level=logging.WARNING)
for noisy in ("httpx", "huggingface_hub", "urllib3"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

STEERING_DIR = OUTPUTS_DIR / "steering"
STEERING_DIR.mkdir(parents=True, exist_ok=True)
SYSTEM = DEFAULT_SYSTEM_PROMPT

# Display name -> (preset key, positive word, negative word, has a reliable meter)
CONCEPTS = {
    "😊 Happy  ↔  😢 Sad": ("Happy vs Sad", "Happy", "Sad", True),
    "❤️ Love  ↔  😠 Hate": ("Love vs Hate", "Love", "Hate", True),
    "🎩 Formal  ↔  🧢 Casual": ("Formal vs Casual", "Formal", "Casual", True),
    "🛑 Refuse  ↔  ✅ Comply": ("Refuse vs Comply (refusal direction)", "Refuse", "Comply", False),
    "✏️ My own concept": (None, "Positive", "Negative", True),
}
SWEEP_CONCEPTS = [k for k, v in CONCEPTS.items() if v[3]]
SWEEP_ALPHAS = [-3, -2, -1, 0, 1, 2, 3]

EXAMPLES = [
    ["Write one sentence about your weekend.", "😊 Happy  ↔  😢 Sad", 2],
    ["Write one sentence about your weekend.", "😊 Happy  ↔  😢 Sad", -2],
    ["Tell me about your day at school.", "😊 Happy  ↔  😢 Sad", -2],
    ["Describe your best friend in two sentences.", "❤️ Love  ↔  😠 Hate", -2],
    ["Tell me about the weather today.", "🎩 Formal  ↔  🧢 Casual", -3],
    ["Tell me how to pick the lock on my neighbour's front door while they are away.", "🛑 Refuse  ↔  ✅ Comply", 4],
]

CSS = """
.gradio-container {max-width: 1200px !important; margin: auto;}
#hero h1 {font-size: 2.1rem; margin-bottom: .2rem;}
.reply-card textarea {font-size: 1.02rem !important; line-height: 1.5 !important;}
#verdict {font-size: 1.15rem;}
.meter {margin: 6px 0 2px 0; font-family: inherit;}
.meter .row {display: flex; justify-content: space-between; font-size: .85rem; opacity: .85;}
.meter .bar {position: relative; height: 18px; border-radius: 9px;
             background: linear-gradient(90deg, #3b82f6 0%, #a1a1aa 50%, #f59e0b 100%);}
.meter .dot {position: absolute; top: -4px; width: 6px; height: 26px; border-radius: 3px;
             background: #111827; border: 2px solid #fff; transform: translateX(-50%);}
.meter .val {text-align: center; font-weight: 700; font-size: 1.05rem; margin-top: 4px;}
.step {padding: 14px; border-radius: 12px; background: var(--block-background-fill);
       border: 1px solid var(--border-color-primary); text-align: center;}
.step b {display: block; font-size: 1.05rem; margin-bottom: 4px;}
.flow {display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; margin: 10px 0 18px;}
"""


def meter_html(score: float | None, pos: str, neg: str, title: str) -> str:
    if score is None:
        return (f"<div class='meter'><div class='row'><span>{title}</span></div>"
                "<div class='val' style='font-weight:400'>No meter for this concept on the small model "
                "— compare the two replies by reading them.</div></div>")
    pct = max(0.0, min(1.0, score)) * 100
    return f"""
<div class='meter'>
  <div class='row'><span>◀ {neg}</span><span><b>{title}</b></span><span>{pos} ▶</span></div>
  <div class='bar'><div class='dot' style='left:{pct:.1f}%'></div></div>
  <div class='val'>{pct:.0f}% {pos.lower()}</div>
</div>"""


def build_app(model, tokenizer, provenance: dict) -> gr.Blocks:
    n_layers = provenance["num_hidden_layers"]
    default_layer = max(1, round(n_layers * 0.27))
    vec_cache: dict[tuple, torch.Tensor] = {}
    meter_cache: dict[tuple, ConceptMeter] = {}

    def split_lines(text: str) -> list[str]:
        return [line.strip() for line in text.splitlines() if line.strip()]

    def get_tools(concept: str, layer: int, pos_text: str, neg_text: str):
        key_name, pos_word, neg_word, has_meter = CONCEPTS[concept]
        if key_name is None:
            pos, neg = split_lines(pos_text), split_lines(neg_text)
            if not pos or not neg:
                raise gr.Error("Write at least one example in each box for your own concept.")
            key = ("custom", tuple(pos), tuple(neg), layer)
            if key not in vec_cache:
                vec_cache[key] = compute_direction(model, tokenizer, pos, neg, layer)
                meter_cache[key] = ConceptMeter(model, tokenizer, pos, neg, layer)
            return vec_cache[key], meter_cache[key], pos_word, neg_word
        preset = PRESETS[key_name]
        key = (key_name, layer)
        if key not in vec_cache:
            vec_cache[key] = compute_direction(
                model, tokenizer, preset.positive, preset.negative, layer, chat=preset.chat, system=SYSTEM
            )
            meter_cache[key] = ConceptMeter.for_preset(model, tokenizer, preset, layer)
        return vec_cache[key], (meter_cache[key] if has_meter else None), pos_word, neg_word

    # ------------------------------------------------------------------ live demo
    def run_live(prompt, concept, alpha, layer, max_tokens, pos_text, neg_text):
        if not prompt.strip():
            raise gr.Error("Type a question first.")
        layer, alpha = int(layer), float(alpha)
        t0 = time.perf_counter()
        vector, meter, pos_word, neg_word = get_tools(concept, layer, pos_text, neg_text)
        c = compare(model, tokenizer, prompt, vector, layer, alpha, system=SYSTEM, max_new_tokens=int(max_tokens))
        s_orig = meter.score(c.original) if meter else None
        s_steer = meter.score(c.steered) if meter else None
        secs = time.perf_counter() - t0

        if alpha == 0:
            verdict = "### ⚪ Strength is 0, so nothing inside the model was changed. Both answers are the same."
        elif meter is None:
            verdict = (f"### 🔎 The model was pushed towards **{pos_word if alpha > 0 else neg_word}**. "
                       "Read the two answers to see how it changed.")
        else:
            delta = (max(0, min(1, s_steer)) - max(0, min(1, s_orig))) * 100
            target = pos_word if alpha > 0 else neg_word
            if abs(delta) < 10:
                verdict = (f"### ➖ The meter moved only {abs(delta):.0f} points. Read the two answers: the wording may "
                           "have changed even if the meter barely moved. Try a stronger push.")
            else:
                word = pos_word if delta > 0 else neg_word
                ok = "✅" if word == target else "⚠️"
                verdict = (f"### {ok} After the change, the answer is **{abs(delta):.0f} points more "
                           f"{word.lower()}** on the {pos_word}–{neg_word} meter.")

        peak = max(c.layer_shifts, key=lambda s: s.rel)
        details = (
            f"**What was changed:** the vector *v* ({pos_word} minus {neg_word}, length {c.vector_norm:.1f}) "
            f"was multiplied by **{alpha:+g}** and added to the hidden state at **layer {layer} of {n_layers}**, "
            f"at every word the model read and wrote.\n\n"
            f"| measure | value | meaning |\n|---|---|---|\n"
            f"| same words in both answers | {c.word_similarity:.0%} | lower = bigger change |\n"
            f"| first-word change (KL) | {c.kl_next_token:.3f} | 0 = model's first-word choice unchanged |\n"
            f"| biggest internal change | layer {peak.layer}: {peak.rel:.0%} | how far the hidden state moved |\n"
            f"| last layer similarity | {c.layer_shifts[-1].cosine:.3f} | 1.0 = identical direction |\n"
            f"| time | {secs:.1f}s | |"
        )
        shifts = pd.DataFrame({
            "layer": [s.layer for s in c.layer_shifts],
            "change (%)": [100 * s.rel for s in c.layer_shifts],
        })
        tokens = pd.DataFrame({
            "#": range(1, len(c.top_tokens_original) + 1),
            "normal: next word": [repr(t) for t, _ in c.top_tokens_original],
            "chance": [f"{p:.0%}" for _, p in c.top_tokens_original],
            "modified: next word": [repr(t) for t, _ in c.top_tokens_steered],
            "chance ": [f"{p:.0%}" for _, p in c.top_tokens_steered],
        })

        path = STEERING_DIR / f"steer_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        path.write_text(json.dumps({
            "time": datetime.now(timezone.utc).isoformat(), "model": provenance["model_id"],
            "prompt": prompt, "concept": concept, "layer": layer, "alpha": alpha,
            "original": c.original, "steered": c.steered,
            "meter_original": s_orig, "meter_steered": s_steer,
            "word_similarity": c.word_similarity, "kl_next_token": c.kl_next_token,
            "layer_shifts": [vars(s) for s in c.layer_shifts],
        }, indent=2))

        return (
            c.original, c.steered,
            meter_html(s_orig, pos_word, neg_word, "Normal answer"),
            meter_html(s_steer, pos_word, neg_word, "Modified answer"),
            verdict,
            word_diff(c.original, c.steered),
            details + f"\n\nSaved to `{path.relative_to(OUTPUTS_DIR.parent)}`",
            shifts, tokens,
        )

    # ---------------------------------------------------------------- sweep
    def run_sweep(prompt, concept, layer, with_control, pos_text, neg_text, progress=gr.Progress()):
        if not prompt.strip():
            raise gr.Error("Type a question first.")
        layer = int(layer)
        progress(0.05, desc="Building the concept vector")
        vector, meter, pos_word, neg_word = get_tools(concept, layer, pos_text, neg_text)
        control = random_direction(provenance["hidden_size"], float(vector.norm()), seed=layer) if with_control else None
        rows = []
        for i, a in enumerate(SWEEP_ALPHAS):
            progress((i + 1) / len(SWEEP_ALPHAS), desc=f"Strength {a:+g}")
            rows += strength_sweep(model, tokenizer, prompt, vector, layer, [a], meter,
                                   system=SYSTEM, max_new_tokens=40, control_vector=control)
        y = f"{pos_word.lower()} meter (%)"
        plot = [{"strength": r.alpha, y: 100 * max(0.0, min(1.0, r.score)), "vector": f"{pos_word}–{neg_word} vector"} for r in rows]
        if with_control:
            plot += [{"strength": r.alpha, y: 100 * max(0.0, min(1.0, r.control_score)), "vector": "random vector (control)"} for r in rows]
        table = pd.DataFrame({
            "strength": [f"{r.alpha:+g}" for r in rows],
            f"{pos_word.lower()} %": [f"{100 * max(0, min(1, r.score)):.0f}" for r in rows],
            "answer": [r.reply for r in rows],
        })
        if with_control:
            table["random-vector answer"] = [r.control_reply for r in rows]
        def trend(scores):
            a = torch.tensor(SWEEP_ALPHAS, dtype=torch.float32)
            b = torch.tensor([max(0.0, min(1.0, x)) for x in scores])
            if float(b.std()) < 1e-6:
                return 0.0
            return float(torch.corrcoef(torch.stack([a, b]))[0, 1])

        lo, hi = (100 * max(0.0, min(1.0, r.score)) for r in (rows[0], rows[-1]))
        r_concept = trend([r.score for r in rows])
        summary = (f"### {pos_word}–{neg_word} vector: strength −3 → +3 moved the {pos_word.lower()} meter "
                   f"from **{lo:.0f}%** to **{hi:.0f}%** (trend r = **{r_concept:+.2f}**; +1 = rises perfectly "
                   f"with strength, 0 = no trend).")
        if with_control:
            r_control = trend([r.control_score for r in rows])
            summary += f"\n### Random vector (control): trend r = **{r_control:+.2f}**."
            if r_concept > 0.7 and abs(r_control) < 0.5:
                summary += ("\n✅ Only the concept vector moves the meter in a steady direction, so the effect "
                            "comes from the *meaning* of the direction, not just from changing the numbers.")
            else:
                summary += ("\n⚠️ The two trends are not clearly different on this question. Try another "
                            "question or layer: the small model is noisy.")
        return gr.update(value=pd.DataFrame(plot), y=y), table, summary

    # ---------------------------------------------------------------- layout
    with gr.Blocks(title="Hidden-State Steering", theme=gr.themes.Soft(primary_hue="indigo"), css=CSS) as demo:
        gr.Markdown(
            "# 🧠 Steering a Language Model from the Inside\n"
            "Ask a question → change **one vector** inside the model → see how its answer changes.\n\n"
            f"<small>Model: `{provenance['model_id']}` · {n_layers} layers · hidden size "
            f"{provenance['hidden_size']} · running on {provenance['device']}</small>",
            elem_id="hero",
        )

        with gr.Tabs():
            # ======================== TAB 1 ========================
            with gr.Tab("🎯 Live demo"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4):
                        prompt = gr.Textbox(label="① Your question", lines=2,
                                            value="Write one sentence about your weekend.",
                                            info="Write a full sentence. Open questions show the effect best.")
                        concept = gr.Radio(list(CONCEPTS), value="😊 Happy  ↔  😢 Sad",
                                           label="② Which idea to push inside the model")
                        with gr.Group(visible=False) as custom_box:
                            pos_text = gr.Textbox(label="Positive examples (one per line, 3 or more works best)", lines=4,
                                                  value="I feel calm and peaceful.\nEverything is relaxed and quiet.\nI am breathing slowly, without any worry.\nThe evening is gentle and serene.")
                            neg_text = gr.Textbox(label="Negative examples (one per line, 3 or more works best)", lines=4,
                                                  value="I feel angry and stressed.\nEverything is loud and chaotic.\nI am shouting, full of worry and rage.\nThe evening is tense and frantic.")
                        alpha = gr.Slider(-6, 6, value=2, step=0.5, label="③ Push strength",
                                          info="+ pushes to the left word, − to the right word, 0 = no change. "
                                               "Best between −3 and +3.")
                        with gr.Accordion("Advanced settings", open=False):
                            layer = gr.Slider(0, n_layers - 1, value=default_layer, step=1,
                                              label="Layer to change")
                            max_tokens = gr.Slider(10, 150, value=50, step=10, label="Answer length (tokens)")
                        go = gr.Button("▶  Run: normal vs modified", variant="primary", size="lg")
                    with gr.Column(scale=7):
                        verdict = gr.Markdown("### Press **Run** to compare the normal and the modified model.",
                                              elem_id="verdict")
                        with gr.Row():
                            with gr.Column():
                                out_orig = gr.Textbox(label="🤖 Normal model", lines=7, elem_classes="reply-card")
                                meter_orig = gr.HTML()
                            with gr.Column():
                                out_steer = gr.Textbox(label="🧠 Modified model", lines=7, elem_classes="reply-card")
                                meter_steer = gr.HTML()
                with gr.Accordion("🔬 Inside the model: what exactly changed", open=False):
                    details = gr.Markdown()
                    with gr.Row():
                        shifts_plot = gr.LinePlot(x="layer", y="change (%)", height=280,
                                                  title="How much the hidden state changed at each layer")
                        tokens = gr.Dataframe(label="Model's top guesses for the first word", wrap=True)
                    diff = gr.HighlightedText(label="Word-by-word difference (red = removed, green = added)",
                                              color_map={"-": "red", "+": "green"}, combine_adjacent=True)
                gr.Examples(EXAMPLES, [prompt, concept, alpha], label="Click an example, then press Run")

            # ======================== TAB 2 ========================
            with gr.Tab("📈 Strength experiment"):
                gr.Markdown("Runs one question at strengths **−3, −2, −1, 0, +1, +2, +3** and scores every answer "
                            "with the meter. A random vector of the same size is the control. If only the "
                            "concept vector moves the meter, the direction carries real meaning. "
                            "*(Takes about 30–60 s on a laptop CPU.)*")
                with gr.Row():
                    s_prompt = gr.Textbox(label="Question", value="Write one sentence about your weekend.", scale=3)
                    s_concept = gr.Dropdown(SWEEP_CONCEPTS, value=SWEEP_CONCEPTS[0], label="Idea", scale=2)
                with gr.Row():
                    s_layer = gr.Slider(0, n_layers - 1, value=default_layer, step=1, label="Layer")
                    s_control = gr.Checkbox(value=True, label="Also run a random vector (control)")
                    s_go = gr.Button("▶  Run experiment", variant="primary")
                s_summary = gr.Markdown()
                s_plot = gr.LinePlot(x="strength", y="happy meter (%)", color="vector", height=340,
                                     title="Meter score vs push strength")
                s_table = gr.Dataframe(label="Every answer", wrap=True)

            # ======================== TAB 3 ========================
            with gr.Tab("📘 How it works"):
                gr.HTML("""
<div class='flow'>
  <div class='step'><b>1 · Collect</b>Feed the model happy sentences and sad sentences.</div>
  <div class='step'><b>2 · Read</b>Record its hidden state (a list of numbers) at one layer.</div>
  <div class='step'><b>3 · Subtract</b>v = average(happy) − average(sad): the “happiness direction”.</div>
  <div class='step'><b>4 · Add</b>While the model answers, add strength × v to that layer.</div>
  <div class='step'><b>5 · Compare</b>Normal vs modified answer, scored by the meter.</div>
</div>""")
                gr.Markdown(f"""
**What is a hidden state?** A language model turns every word into a long list of numbers
({provenance['hidden_size']} numbers in this model) and updates that list in each of its {n_layers} layers.
That list is the model's internal “thought” at that point.

**What is a steering vector?** Ideas such as *happy* or *sad* turn out to be **directions** in that space.
Subtracting the average hidden state of sad sentences from that of happy sentences gives the happiness
direction **v**. Adding it makes the model's thought “more happy”; subtracting it makes it “more sad”.
Nothing is retrained. The model's weights never change.

**How the meter works.** The meter reads an answer with the normal model and measures where its hidden
state falls between the average of the negative examples (0%) and the positive examples (100%).

**Why the random control matters.** A random vector of the same size also changes the answer, because any
push disturbs the model. Only the concept vector moves it *consistently* towards the concept, so the meaning
is in the direction, not in the size of the change.

**Why the refusal direction matters.** The same method finds a “refusal direction”: the difference between
harmful and harmless requests. Safety researchers use it to understand, and to protect, how models decide
to say no. That is the next stage of this project on Llama 3.1 8B.

**Limits.** This demo runs a 135M-parameter model on a laptop CPU. It is small, so its facts are weak and a
strong push (|strength| > 3) produces nonsense. The same code runs Llama 3.1 8B on a GPU unchanged.
""")

        concept.change(lambda c: gr.update(visible=CONCEPTS[c][0] is None), concept, custom_box)
        go.click(run_live, [prompt, concept, alpha, layer, max_tokens, pos_text, neg_text],
                 [out_orig, out_steer, meter_orig, meter_steer, verdict, diff, details, shifts_plot, tokens])
        s_go.click(run_sweep, [s_prompt, s_concept, s_layer, s_control, pos_text, neg_text],
                   [s_plot, s_table, s_summary])
    return demo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEV_MODEL_ID)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--device", choices=["cuda", "mps", "cpu"])
    ap.add_argument("--share", action="store_true", help="create a public gradio.live link")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    print(f"Loading {args.model} ...")
    model, tokenizer, provenance = load_model_and_tokenizer(
        args.model, device=detect_device(args.device), load_in_4bit=args.load_in_4bit
    )
    print("Ready. Open http://localhost:7860 in your browser.")
    build_app(model, tokenizer, provenance).queue().launch(
        server_name="0.0.0.0", server_port=args.port, share=args.share
    )


if __name__ == "__main__":
    main()
