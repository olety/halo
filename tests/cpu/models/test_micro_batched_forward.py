"""The micro-batched labelled forward against one forward on a tiny causal LM: row ranges, the loss, logits and every
gradient of a split step, the loss gradient read off the first step and checked on later ones, the calls it leaves
whole and the outputs it refuses."""

import contextlib
import inspect

import pytest
import torch
import torch.nn as nn

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.micro_batched_forward import install_micro_batched_forward, micro_batch_row_ranges
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

VOCAB = 128
ROWS = 6
ROW_TOKENS = 12
# Two rows a micro-batch: three micro-batches a step.
BOUND = 2 * ROW_TOKENS
# The factor a data-parallel trainer multiplies the loss by before its backward (average_tokens_across_devices).
LOSS_SCALE = 4.0
# One forward and three micro-batches sum their gradients in different orders.
PARITY_RTOL = 1e-5


@pytest.mark.parametrize(
    ("rows", "row_tokens", "bound", "sizes"),
    [
        (32, 1024, 8192, [8, 8, 8, 8]),
        (11, 4096, 8192, [2, 2, 2, 2, 2, 1]),
        (20, 2048, 8192, [4, 4, 4, 4, 4]),
        (3, 16384, 8192, [1, 1, 1]),
        (1, 32768, 8192, None),
        (4, 1024, 8192, None),
        (9, 1024, 4096, [3, 3, 3]),
    ],
)
def test_row_ranges_are_the_fewest_within_the_bound(rows, row_tokens, bound, sizes):
    ranges = micro_batch_row_ranges(rows, row_tokens, bound)
    if sizes is None:
        assert ranges is None
        return
    assert [stop - start for start, stop in ranges] == sizes
    assert ranges[0][0] == 0 and ranges[-1][1] == rows
    assert all(left[1] == right[0] for left, right in zip(ranges, ranges[1:], strict=False))


def _model() -> nn.Module:
    torch.manual_seed(0)
    return tiny_family_model(TINY_DENSE_FAMILIES["qwen3"], overrides={"num_hidden_layers": 2, "vocab_size": VOCAB})


def _batch(step: int) -> dict:
    generator = torch.Generator().manual_seed(step)
    input_ids = torch.randint(0, VOCAB, (ROWS, ROW_TOKENS), generator=generator)
    labels = input_ids.clone()
    labels[:, : 3 + step % 3] = LABEL_IGNORE_INDEX
    labels[1, :] = LABEL_IGNORE_INDEX
    return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids), "labels": labels}


def _step(model: nn.Module, batch: dict, scale: float = LOSS_SCALE):
    """One trainer step's forward and backward; returns the output and every gradient."""
    model.zero_grad(set_to_none=True)
    targets = torch.tensor(int((batch["labels"][:, 1:] != LABEL_IGNORE_INDEX).sum()))
    output = model(**batch, use_cache=False, num_items_in_batch=targets)
    (output.loss * scale).backward()
    return output, {name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None}


class _CountingHold:
    def __init__(self):
        self.entered = 0

    @contextlib.contextmanager
    def __call__(self):
        self.entered += 1
        yield


def _rel(actual: torch.Tensor, reference: torch.Tensor) -> float:
    return float((actual - reference).norm() / reference.norm().clamp(min=1e-30))


def _split_and_whole():
    whole, split = _model().train(), _model().train()
    hold = _CountingHold()
    wrapper = install_micro_batched_forward(split, BOUND, ROW_TOKENS, hold)
    return whole, split, wrapper, hold


def test_a_split_step_matches_one_forward():
    whole, split, wrapper, hold = _split_and_whole()
    for step in range(3):
        batch = _batch(step)
        expected, expected_grads = _step(whole, batch)
        output, grads = _step(split, batch)
        # The first step runs whole to read the loss gradient; the next ones run three micro-batches.
        assert hold.entered == 2 * step
        assert float(wrapper.loss_gradient) == LOSS_SCALE
        assert torch.allclose(output.loss, expected.loss, rtol=PARITY_RTOL)
        assert torch.allclose(output.logits, expected.logits, rtol=PARITY_RTOL, atol=1e-6)
        assert expected_grads.keys() == grads.keys()
        for name, reference in expected_grads.items():
            assert _rel(grads[name], reference) < PARITY_RTOL, (step, name)


def test_a_changed_loss_gradient_fails_the_step():
    _, split, _, _ = _split_and_whole()
    _step(split, _batch(0))
    with pytest.raises(RuntimeError, match="loss gradient changed"):
        _step(split, _batch(1), scale=2 * LOSS_SCALE)


def test_calls_it_cannot_split_run_whole():
    model = _model().train()
    calls = []
    forward = model.forward

    def counted(*args, **kwargs):
        calls.append(kwargs.get("labels"))
        return forward(*args, **kwargs)

    model.forward = counted
    install_micro_batched_forward(model, BOUND, ROW_TOKENS, _CountingHold())
    batch = _batch(0)
    _step(model, batch)
    calls.clear()
    targets = torch.tensor(1)
    model(input_ids=batch["input_ids"], use_cache=False)
    model(**batch, use_cache=False)
    model(**batch, use_cache=False, num_items_in_batch=targets, position_ids=torch.arange(ROW_TOKENS)[None])
    with torch.no_grad():
        model(**batch, use_cache=False, num_items_in_batch=targets)
    model.eval()
    model(**batch, use_cache=False, num_items_in_batch=targets)
    assert len(calls) == 5


def test_an_output_it_cannot_assemble_is_refused():
    model = _model().train()
    forward = model.forward

    def with_hidden_states(**kwargs):
        return forward(**kwargs, output_hidden_states=True)

    model.forward = with_hidden_states
    install_micro_batched_forward(model, BOUND, ROW_TOKENS, _CountingHold())
    with pytest.raises(ValueError, match="hidden_states"):
        _step(model, _batch(0))


def test_install_is_idempotent_and_keeps_the_forward_signature():
    model = _model()
    signature = inspect.signature(model.forward)
    first = install_micro_batched_forward(model, BOUND, ROW_TOKENS, _CountingHold())
    assert install_micro_batched_forward(model, BOUND, ROW_TOKENS, _CountingHold()) is first
    assert model.forward is first
    assert inspect.signature(model.forward) == signature


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
