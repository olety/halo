"""``halo.models.streamed_lora_linear``: which LoRA linears take the streamed forward, PEFT's own forward for every
other call, and the streamed term's output and gradients against PEFT's. The stream's bits against cuBLAS are checked
on the GPU (tests/gpu/kernels/test_lora_up_accumulate.py)."""

import pytest
import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn

from halo.models import streamed_lora_linear
from halo.models.streamed_lora_linear import install_streamed_lora_linears


def _adapted(rank: int = 16, alpha: int = 32, dtype: torch.dtype = torch.float64) -> nn.Module:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(32, 48, bias=False), nn.Linear(48, 32, bias=True)).to(dtype)
    adapted = get_peft_model(model, LoraConfig(r=rank, lora_alpha=alpha, target_modules=["0", "1"]))
    for name, param in adapted.named_parameters():
        if "lora_B" in name:
            nn.init.normal_(param, std=0.1)
    return adapted


def _step(model: nn.Module, x: torch.Tensor) -> dict[str, torch.Tensor]:
    model.zero_grad()
    x = x.clone().requires_grad_()
    out = model(x)
    out.square().sum().backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    return {"out": out.detach(), "x": x.grad, **grads}


@pytest.fixture(autouse=True)
def _no_token_floor(monkeypatch):
    monkeypatch.setenv(streamed_lora_linear.MIN_TOKENS_SWITCH, "0")


def test_every_plain_lora_linear_takes_the_streamed_forward_once():
    model = _adapted()
    assert install_streamed_lora_linears(model) == (2, [])
    assert install_streamed_lora_linears(model) == (2, [])
    assert all("forward" in vars(m) for m in model.modules() if type(m) is LoraLinear)


def test_a_hooked_lora_linear_keeps_peft_forward():
    model = _adapted()
    hooked = model.base_model.model[0]
    hooked.register_forward_hook(lambda *_args: None)
    installed, refused = install_streamed_lora_linears(model)
    assert installed == 1 and len(refused) == 1 and "hook" in refused[0]
    assert "forward" not in vars(hooked)


@pytest.mark.parametrize("scaling", [(16, 32), (16, 16 * 2**0.5)], ids=["power-of-two", "rslora-like"])
def test_the_streamed_term_matches_peft_within_rounding(scaling, monkeypatch):
    """Where the stream takes the operands the term runs as LoRATerm (on the CPU its addmm): output and every gradient
    equal PEFT's chain to fp64 rounding."""
    rank, alpha = scaling
    x = torch.randn(3, 5, 32, dtype=torch.float64)
    want = _step(_adapted(rank, alpha), x)
    model = _adapted(rank, alpha)
    install_streamed_lora_linears(model)
    calls = []
    monkeypatch.setattr(streamed_lora_linear, "lora_up_accumulate_refusal", lambda *args: calls.append(1))
    got = _step(model, x)
    assert len(calls) == 2
    assert got.keys() == want.keys()
    for name, value in want.items():
        torch.testing.assert_close(got[name], value, rtol=1e-12, atol=1e-12, msg=name)


def test_peft_forward_runs_with_adapters_off_merged_or_the_stream_refusing(monkeypatch):
    x = torch.randn(4, 32, dtype=torch.float64)
    model = _adapted()
    want = _step(model, x)
    install_streamed_lora_linears(model)
    # On the CPU the stream refuses: PEFT's own sum, bit for bit.
    for name, value in _step(model, x).items():
        assert torch.equal(value, want[name]), name
    terms = []
    monkeypatch.setattr(streamed_lora_linear.LoRATerm, "apply", lambda *args: terms.append(1))
    monkeypatch.setattr(streamed_lora_linear, "lora_up_accumulate_refusal", lambda *args: None)
    with model.disable_adapter():
        model(x)
    model.merge_adapter()
    model(x)
    assert terms == []


def test_a_run_or_a_call_under_the_token_floor_keeps_peft_forward(monkeypatch):
    """Under the floor a run installs nothing; on an installed linear a call with fewer tokens (a micro-batch) runs
    PEFT's forward, and one at the floor runs the term."""
    monkeypatch.setenv(streamed_lora_linear.MIN_TOKENS_SWITCH, "8")
    model = _adapted()
    installed, refused = install_streamed_lora_linears(model, tokens_per_forward=7)
    assert installed == 0 and len(refused) == 1 and streamed_lora_linear.MIN_TOKENS_SWITCH in refused[0]
    assert not any("forward" in vars(m) for m in model.modules())
    assert install_streamed_lora_linears(model, tokens_per_forward=8) == (2, [])
    terms = []
    monkeypatch.setattr(streamed_lora_linear, "lora_up_accumulate_refusal", lambda *args: terms.append(1))
    model(torch.randn(7, 32, dtype=torch.float64))
    assert terms == []
    model(torch.randn(2, 4, 32, dtype=torch.float64))
    assert terms == [1, 1]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
