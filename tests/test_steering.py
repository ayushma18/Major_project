"""Steering tests: the hook changes exactly what it should, and nothing after exit."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.activations import ActivationCapture, CaptureConfig  # noqa: E402
from src.steering import (  # noqa: E402
    PRESETS,
    SteeringHook,
    compare,
    compute_direction,
    random_direction,
    word_diff,
)

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
LAYER = 8


@pytest.fixture(scope="module")
def model_and_tokenizer():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
    model.eval()
    return model, tok


def _resid(model, enc):
    with ActivationCapture(model, CaptureConfig(sites=("resid_post",), token_position="all")) as cap:
        with torch.inference_mode():
            model(**enc, use_cache=False)
        return cap.stacked()["resid_post"][:, 0]  # [layers, seq, hidden]


def test_hook_adds_exactly_alpha_v_at_layer(model_and_tokenizer):
    model, tok = model_and_tokenizer
    enc = tok("Hello there", return_tensors="pt")
    v = torch.randn(model.config.hidden_size)
    base = _resid(model, enc)
    with SteeringHook(model, LAYER, v, alpha=2.0):
        steered = _resid(model, enc)
    # Layers before the steered one are untouched.
    assert torch.equal(base[:LAYER], steered[:LAYER])
    # The steered layer's output is shifted by exactly 2v at every position.
    assert torch.allclose(steered[LAYER] - base[LAYER], (2.0 * v).expand_as(base[LAYER]), atol=1e-4)


def test_hook_is_removed_on_exit(model_and_tokenizer):
    model, tok = model_and_tokenizer
    enc = tok("Hello there", return_tensors="pt")
    base = _resid(model, enc)
    with SteeringHook(model, LAYER, torch.ones(model.config.hidden_size), alpha=5.0):
        pass
    assert torch.equal(base, _resid(model, enc))


def test_zero_alpha_gives_identical_output(model_and_tokenizer):
    model, tok = model_and_tokenizer
    p = PRESETS["Happy vs Sad"]
    v = compute_direction(model, tok, p.positive, p.negative, LAYER)
    c = compare(model, tok, "Say hi.", v, LAYER, 0.0, max_new_tokens=15)
    assert c.original == c.steered
    assert c.kl_next_token == pytest.approx(0.0, abs=1e-6)


def test_direction_shape_and_random_norm(model_and_tokenizer):
    model, tok = model_and_tokenizer
    p = PRESETS["Refuse vs Comply (refusal direction)"]
    v = compute_direction(model, tok, p.positive, p.negative, LAYER, chat=True)
    assert v.shape == (model.config.hidden_size,)
    r = random_direction(model.config.hidden_size, float(v.norm()))
    assert float(r.norm()) == pytest.approx(float(v.norm()), rel=1e-5)


def test_word_diff():
    assert word_diff("a b c", "a x c") == [("a ", None), ("b ", "-"), ("x ", "+"), ("c ", None)]


def test_concept_meter_ranks_happy_above_sad(model_and_tokenizer):
    from src.steering import ConceptMeter

    model, tok = model_and_tokenizer
    meter = ConceptMeter.for_preset(model, tok, PRESETS["Happy vs Sad"], LAYER)
    happy = meter.score("What a wonderful day! I'm so happy, we laughed and celebrated.")
    sad = meter.score("What a terrible day. I'm so sad, we cried and mourned.")
    assert happy > sad
