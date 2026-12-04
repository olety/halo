"""The fused LoRA block's frozen base in FP8 on a tiny Muse Glimmer: bf16 unless HALO_FUSED_LORA_BLOCK_FP8 asks, one
log line saying which and why; under 1 every bf16 base weight is freed, only the eight frozen base GEMMs touch FP8
(the adapters, norms, attention, head, loss and optimizer run the bf16 step's ops in its dtypes), the step stays near
the bf16 one and is the same under every checkpointing mode; under emulate the weights are rounded in place and the
step is the FP8 one within fp32 rounding."""

import collections
import gc
import logging
import sys

import pytest
import torch
import torch.utils._pytree as pytree
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode

from halo.kernels import frozen_fp8_linear as fp8
from halo.kernels.frozen_fp8_linear import (
    FP8_DTYPE,
    FrozenFP8Weight,
    blockwise_fp8_refusal,
    dequantize_weight_128x128,
    quantize_weight_128x128,
)
from halo.models import gradient_checkpointing_plan
from halo.models.fused_lora_block import (
    ADAPTED_PROJECTIONS,
    FP8_SWITCH,
    UNADAPTED_PROJECTIONS,
    install_fused_lora_blocks,
)
from halo.models.gradient_checkpointing_plan import LayerCheckpointingMode, apply_checkpointing_policy
from tests.common.fused_lora_block_models import adapted, batch, loss_and_grads, pair_findings
from tests.common.repo import probe_findings
from tests.common.tiny_models import TINY_MUSE_GLIMMER_FAMILY, tiny_family_model

LOG = "halo.models.fused_lora_block"
SWITCH_LINE = "Frozen base GEMMs of the fused LoRA block:"
# head_dim 128 over one key head makes q, k, v and the attention gate 256, 128, 128 and 256 wide: 128-row blocks, so
# the FP8 path packs them; the default tiny widths (k and v 64) run them unpacked.
PACKED = {"head_dim": 128, "num_attention_heads": 2, "num_key_value_heads": 1}
FP8_FILE = fp8.__file__
MATMULS = {
    torch.ops.aten.mm.default,
    torch.ops.aten.addmm.default,
    torch.ops.aten.bmm.default,
    torch.ops.aten.baddbmm.default,
    torch.ops.aten._scaled_mm.default,
    torch.ops.aten._scaled_mm_v2.default,
}


def _model(*, layers: int = 2, packed: bool = True, dtype: torch.dtype = torch.bfloat16) -> torch.nn.Module:
    """The row's case: the block installed before the adapters wrap, the adapters in the model's dtype (the trainer's
    cast), every lora_B non-zero; the same weights on every call."""
    torch.manual_seed(0)
    overrides = {"num_hidden_layers": layers, **(PACKED if packed else {})}
    model = tiny_family_model(TINY_MUSE_GLIMMER_FAMILY, overrides=overrides).to(dtype)
    assert install_fused_lora_blocks(model, use_liger_kernel=False) is None
    model = adapted(model)
    generator = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_" in name:
                parameter.data = parameter.data.to(dtype)
            if "lora_B" in name:
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.05)
    return model.train()


def _layers(model) -> list:
    return [m for m in model.modules() if type(m).__name__ == "MuseGlimmerTextDecoderLayer"]


def _bases(layer) -> list:
    """The eight frozen base linears: the seven adapted projections' base layers, then the attention gate."""
    projections = [getattr(getattr(layer, a), b) for a, b in ADAPTED_PROJECTIONS + UNADAPTED_PROJECTIONS]
    return [p.get_base_layer() if hasattr(p, "get_base_layer") else p for p in projections]


def _switch_lines(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.getMessage().startswith(SWITCH_LINE)]


def _step(model, autocast=torch.bfloat16):
    return loss_and_grads(model, *batch(model), autocast)


@pytest.mark.parametrize(
    ("value", "why", "level"),
    [
        (None, "bf16 (HALO_FUSED_LORA_BLOCK_FP8 unset; 1 runs them in FP8", logging.INFO),
        ("0", "bf16 (HALO_FUSED_LORA_BLOCK_FP8=0)", logging.INFO),
        ("fp4", "bf16 (HALO_FUSED_LORA_BLOCK_FP8='fp4' is none of 0, 1, emulate)", logging.WARNING),
    ],
    ids=["unset", "zero", "invalid"],
)
def test_the_frozen_base_stays_bf16_unless_the_switch_asks_and_one_line_says_why(
    caplog, monkeypatch, value, why, level
):
    """Off by default, on CPU as everywhere: no weight quantized or rounded, the step the eager layer's bit for bit."""
    caplog.set_level(logging.INFO, logger=LOG)
    if value is None:
        monkeypatch.delenv(FP8_SWITCH, raising=False)
    else:
        monkeypatch.setenv(FP8_SWITCH, value)
    fused = _model(dtype=torch.float32)
    reference = adapted(tiny_family_model(TINY_MUSE_GLIMMER_FAMILY, overrides={"num_hidden_layers": 2, **PACKED}))
    reference.load_state_dict(fused.state_dict())
    reference.train()
    assert pair_findings(reference, fused, rtol=0, atol=0) == []
    (line,) = _switch_lines(caplog)
    assert line.getMessage().startswith(f"{SWITCH_LINE} {why}") and line.levelno == level
    for layer in _layers(fused):
        assert not hasattr(layer, "_halo_fused_lora_block_fp8_mode")
        assert all(
            base.weight.numel() > 0 and not hasattr(base, "_halo_fused_lora_block_fp8_weight")
            for base in _bases(layer)
        )
    assert not any("FP8" in r.getMessage() for r in caplog.records if r.getMessage().startswith("Fused LoRA block:"))


def test_the_fp8_gemm_runs_on_sm90_only(monkeypatch):
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    for capability, refused in (((9, 0), False), ((8, 9), True), ((10, 0), True)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device, c=capability: c)
        assert (blockwise_fp8_refusal(torch.device("cuda")) is not None) == refused
    assert blockwise_fp8_refusal(torch.device("cpu")) is None


def test_fp8_frees_every_bf16_base_weight(caplog, monkeypatch):
    """After the first step each base linear holds its FP8 weight and an empty frozen bf16 parameter, and no storage
    of a bf16 base weight is alive. The negative control: a weight held outside the model stays alive."""
    caplog.set_level(logging.INFO, logger=LOG)
    monkeypatch.setenv(FP8_SWITCH, "1")
    model = _model()
    bases = [base for layer in _layers(model) for base in _bases(layer)]
    shapes = [tuple(base.weight.shape) for base in bases]
    storages = [StorageWeakRef(base.weight.untyped_storage()) for base in bases]
    held_outside = bases[6].weight  # layer 0's mlp.down_proj, its own storage
    _step(model)
    gc.collect()
    alive = [not ref.expired() for ref in storages]
    assert alive == [i == 6 for i in range(len(bases))]
    del held_outside
    gc.collect()
    assert storages[6].expired()
    for base, shape in zip(bases, shapes, strict=True):
        weight = base._halo_fused_lora_block_fp8_weight
        assert isinstance(weight, FrozenFP8Weight) and weight.qdata.dtype == FP8_DTYPE
        assert (weight.out_features, weight.in_features) == shape
        assert base.weight.numel() == 0 and base.weight.dtype == torch.bfloat16 and not base.weight.requires_grad
    (line,) = _switch_lines(caplog)
    assert line.getMessage().startswith(f"{SWITCH_LINE} FP8 (HALO_FUSED_LORA_BLOCK_FP8=1) in 2 of 2 layers")
    census = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Fused LoRA block:")]
    assert census[-1].startswith("Fused LoRA block: 2 of 2 text decoder layers fused, 2 of them with q, k, v")
    assert census[-1].endswith("Frozen base GEMMs in FP8 in 2 of them.")


def _called_from_the_fp8_module() -> bool:
    frame = sys._getframe(1)
    while frame is not None:
        if frame.f_code.co_filename == FP8_FILE:
            return True
        frame = frame.f_back
    return False


class _StepOps(TorchDispatchMode):
    """Every op of a training step: the ones a float8 tensor goes into or comes out of outside the FP8 module's code,
    and every matmul outside it with its operands' dtypes, shapes and storages."""

    def __init__(self):
        super().__init__()
        self.fp8_outside, self.matmuls = [], []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if _called_from_the_fp8_module():
            return out
        tensors = [t for t in pytree.tree_leaves((args, kwargs, out)) if isinstance(t, torch.Tensor)]
        if any(t.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) for t in tensors):
            self.fp8_outside.append(str(func))
        if func in MATMULS:
            operands = [t for t in pytree.tree_leaves(args) if isinstance(t, torch.Tensor)]
            signature = (str(func), tuple((t.dtype, tuple(t.shape)) for t in operands))
            self.matmuls.append((signature, {t.untyped_storage().data_ptr() for t in operands}))
        return out


def _recorded_step(model) -> tuple[_StepOps, torch.Tensor, dict, torch.optim.Optimizer]:
    """One training step as the row runs it (forward and backward under bf16 autocast, then AdamW on the adapters),
    every op recorded."""
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-4, foreach=False)
    with _StepOps() as ops:
        loss, grads = _step(model)
        optimizer.step()
    return ops, loss, grads, optimizer


@pytest.mark.parametrize("packed", [True, False], ids=["packed", "unpacked"])
def test_only_the_eight_frozen_base_gemms_touch_fp8(monkeypatch, packed):
    """Under 1, no op outside the FP8 module sees a float8 tensor; outside it, the step runs exactly the bf16 step's
    matmuls but the frozen base ones (the adapters' A and B, the attention, the head, forward and backward), with the
    same operand dtypes and shapes; every FP8 GEMM multiplies one of the eight frozen base weights of a layer (the
    seven adapted projections' bases and the attention gate, itself a frozen base GEMM), each in the forward and in
    the input gradient; parameters, gradients, the loss and the optimizer's state keep their dtypes."""
    monkeypatch.delenv(FP8_SWITCH, raising=False)
    bf16 = _model(packed=packed)
    base_storages = {b.weight.untyped_storage().data_ptr() for layer in _layers(bf16) for b in _bases(layer)}
    bf16_ops, bf16_loss, bf16_grads, bf16_optimizer = _recorded_step(bf16)

    monkeypatch.setenv(FP8_SWITCH, "1")
    model = _model(packed=packed)
    forward_weights, input_gradient_weights, transposed_from = [], [], {}
    scaled_mm, transpose = fp8.scaled_mm_blockwise, fp8.fp8_transpose

    def recording_transpose(qdata):
        out = transpose(qdata)
        transposed_from[out.untyped_storage().data_ptr()] = qdata.untyped_storage().data_ptr()
        return out

    def recording_scaled_mm(x_fp8, x_scale, w_col, *args):
        storage = w_col.untyped_storage().data_ptr()
        if storage in transposed_from:
            input_gradient_weights.append(transposed_from[storage])
        else:
            forward_weights.append(storage)
        return scaled_mm(x_fp8, x_scale, w_col, *args)

    monkeypatch.setattr(fp8, "fp8_transpose", recording_transpose)
    monkeypatch.setattr(fp8, "scaled_mm_blockwise", recording_scaled_mm)
    ops, loss, grads, optimizer = _recorded_step(model)

    assert ops.fp8_outside == []
    bf16_rest = collections.Counter(sig for sig, storages in bf16_ops.matmuls if not storages & base_storages)
    assert bf16_rest and collections.Counter(sig for sig, _ in ops.matmuls) == bf16_rest
    per_layer = [{b._halo_fused_lora_block_fp8_weight.qdata.untyped_storage().data_ptr() for b in _bases(layer)}
                 for layer in _layers(model)]  # fmt: skip
    assert [len(storages) for storages in per_layer] == [5 if packed else 8] * 2  # q, k, v, gate share one when packed
    expected = set().union(*per_layer)
    # Nothing before layer 0 trains, so no input gradient reaches its attention's input: its q, k, v and gate take
    # none (as in bf16).
    attention = {b._halo_fused_lora_block_fp8_weight.qdata.untyped_storage().data_ptr()
                 for b in _bases(_layers(model)[0])[:3] + _bases(_layers(model)[0])[7:]}  # fmt: skip
    assert set(forward_weights) == expected and set(input_gradient_weights) == expected - attention
    forward_gemms, input_gradient_gemms = (16, 4 + 5) if packed else (16, 4 + 8)
    assert (len(forward_weights), len(input_gradient_weights)) == (forward_gemms, input_gradient_gemms)

    assert loss.dtype == bf16_loss.dtype and grads.keys() == bf16_grads.keys()
    assert all(grads[n].dtype == bf16_grads[n].dtype for n in grads)
    parameters = dict(model.named_parameters())
    for name, parameter in bf16.named_parameters():
        if parameter.numel() and parameters[name].numel():
            assert parameters[name].dtype == parameter.dtype, name
            if not parameter.requires_grad:  # the head, embeddings and norms: untouched
                assert torch.equal(parameters[name], parameter), name
    states = [s for state in optimizer.state.values() for s in state.values() if isinstance(s, torch.Tensor)]
    bf16_states = [s for state in bf16_optimizer.state.values() for s in state.values() if isinstance(s, torch.Tensor)]
    assert [s.dtype for s in states] == [s.dtype for s in bf16_states]
    # E4M3's rounding alone (test_without_its_rounding_the_fp8_step_is_the_bf16_step): on this tiny random model it
    # moves the loss by 1-2e-4 and leaves the adapters' gradient at cosine 0.88-0.91 to bf16's, most of it in layer
    # 0's q and k adapters (the softmax of rounded queries and keys).
    assert abs(loss.item() - bf16_loss.item()) <= 0.01 * abs(bf16_loss.item())
    assert _gradient_cosine(grads, bf16_grads) >= 0.85


def _gradient_cosine(grads: dict, expected: dict) -> float:
    """The cosine of every adapter gradient side by side to the expected ones."""
    names = sorted(expected)
    flat = [torch.cat([g[n].flatten().float() for n in names]) for g in (grads, expected)]
    return torch.nn.functional.cosine_similarity(*flat, dim=0).item()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_without_its_rounding_the_fp8_step_is_the_bf16_step(monkeypatch, dtype):
    """With the codes kept in fp32 (nothing rounded), the FP8 path's step is the bf16 block's: in fp32 to its
    rounding, in bf16 within bf16's. Every scale layout, transpose, packed slice and input gradient is then right, and
    what FP8 changes is the rounding alone."""
    autocast = torch.bfloat16 if dtype == torch.bfloat16 else None
    monkeypatch.delenv(FP8_SWITCH, raising=False)
    bf16_loss, bf16_grads = _step(_model(dtype=dtype), autocast)
    monkeypatch.setenv(FP8_SWITCH, "1")
    monkeypatch.setattr(fp8, "FP8_DTYPE", torch.float32)
    model = _model(dtype=dtype)
    loss, grads = _step(model, autocast)
    assert all(layer._halo_fused_lora_block_fp8_mode == "fp8" for layer in _layers(model))
    names = sorted(bf16_grads)
    flat, bf16_flat = (torch.cat([g[n].flatten().float() for n in names]) for g in (grads, bf16_grads))
    distance = ((flat - bf16_flat).norm() / bf16_flat.norm()).item()
    torch.testing.assert_close(loss, bf16_loss, rtol=1e-5, atol=0)
    assert distance <= (1e-5 if dtype == torch.float32 else 2e-2), distance  # measured 2-4e-6 and 8e-3


def test_the_fp8_step_is_the_same_under_every_checkpointing_mode(monkeypatch):
    """A layer in each mode of the plan (the selective ones keeping the FP8 GEMMs' outputs: the width floor lowered
    for the tiny widths): the forward runs again in the recompute, on the weights quantized once, and the loss and
    gradients equal the unchecked FP8 model's bit for bit."""
    monkeypatch.setattr(gradient_checkpointing_plan, "SELECTIVE_MIN_WIDTH", 8)
    monkeypatch.setenv(FP8_SWITCH, "1")
    modes = [mode.value for mode in LayerCheckpointingMode]
    unchecked, checked = _model(layers=len(modes), dtype=torch.float32), _model(layers=len(modes), dtype=torch.float32)
    checked.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    assert apply_checkpointing_policy(checked, modes) == len(modes) - 1
    assert pair_findings(unchecked, checked, rtol=0, atol=0) == []
    assert all(layer._halo_fused_lora_block_fp8_mode == "fp8" for layer in _layers(checked))


def test_a_cached_call_runs_on_the_dequantized_weights_and_frees_them_again(monkeypatch):
    monkeypatch.setenv(FP8_SWITCH, "1")
    model = _model(dtype=torch.float32)
    ids = batch(model)[0]
    _step(model, autocast=None)
    with torch.no_grad():
        cached = model.eval()(input_ids=ids, use_cache=True).logits
        uncached = model(input_ids=ids, use_cache=False).logits
    assert torch.isfinite(cached).all()
    assert torch.nn.functional.cosine_similarity(cached.flatten(), uncached.flatten(), dim=0) > 0.99
    assert all(base.weight.numel() == 0 for layer in _layers(model) for base in _bases(layer))


def test_emulate_rounds_the_weights_in_place_and_steps_as_fp8_within_fp32_rounding(caplog, monkeypatch):
    """emulate keeps every base weight's dtype and storage, its values each weight's 128x128 E4M3 rounding, and its
    fp32 step (bf16 GEMMs in a bf16 run) equals the FP8 path's CPU step (the dequantized operands' fp32 GEMM)."""
    caplog.set_level(logging.INFO, logger=LOG)
    monkeypatch.setenv(FP8_SWITCH, "emulate")
    emulated = _model(dtype=torch.float32)
    originals = [base.weight.detach().clone() for layer in _layers(emulated) for base in _bases(layer)]
    storages = [base.weight.untyped_storage().data_ptr() for layer in _layers(emulated) for base in _bases(layer)]
    emulated_loss, emulated_grads = _step(emulated, autocast=None)
    (line,) = _switch_lines(caplog)
    assert line.getMessage().startswith(f"{SWITCH_LINE} emulate (HALO_FUSED_LORA_BLOCK_FP8=emulate) in 2 of 2 layers")
    bases = [base for layer in _layers(emulated) for base in _bases(layer)]
    for base, original, storage in zip(bases, originals, storages, strict=True):
        assert base.weight.dtype == torch.float32 and base.weight.untyped_storage().data_ptr() == storage
        assert torch.equal(base.weight, dequantize_weight_128x128(quantize_weight_128x128(original)))
    monkeypatch.setenv(FP8_SWITCH, "1")
    loss, grads = _step(_model(dtype=torch.float32), autocast=None)
    torch.testing.assert_close(emulated_loss, loss, rtol=1e-5, atol=1e-6)
    for name, grad in grads.items():
        torch.testing.assert_close(emulated_grads[name], grad, rtol=1e-4, atol=1e-6, msg=name)


_MARKER = "FUSED_BLOCK_FP8_MISMATCHES:"
_PROBE = """
import logging
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from tests.cpu.models.test_fused_lora_block_fp8 import FP8_SWITCH, _gradient_cosine, _model, _step
messages = []
handler = logging.Handler()
handler.emit = lambda record: messages.append(record.getMessage())
logging.getLogger("halo.models.fused_lora_block").addHandler(handler)
logging.getLogger("halo.models.fused_lora_block").setLevel(logging.INFO)
findings = []
os.environ.pop(FP8_SWITCH, None)
bf16_loss, bf16_grads = _step(_model())
os.environ[FP8_SWITCH] = "1"
loss, grads = _step(_model())
if abs(loss.item() - bf16_loss.item()) > 0.01 * abs(bf16_loss.item()):
    findings.append(f"loss {loss.item()} vs bf16 {bf16_loss.item()}")
if (cosine := _gradient_cosine(grads, bf16_grads)) < 0.85:
    findings.append(f"adapter gradients' cosine {cosine:.4f} to bf16's")
census = "Fused LoRA block: 2 of 2 text decoder layers fused, 2 of them with q, k, v and the attention gate packed"
if not any(m.startswith(census) and "Triton kernels on" in m and m.endswith("FP8 in 2 of them.") for m in messages):
    findings.append(f"census: {messages[-2:]}")
print(MARKER + "|".join(findings))
"""


def test_the_fp8_block_with_its_kernels_steps_near_bf16_under_the_interpreter():
    """The whole FP8 layer on its Triton kernels (the norm, junction, gate and SwiGLU epilogues, the quantizers, the
    side-by-side quantizer of the packed input gradient, the transpose) in a fresh process under the interpreter: the
    loss within 1 % of the bf16 block's and the adapter gradients' cosine to it at least 0.85, the eager path's bar;
    the census says every
    layer runs packed on the kernels with its frozen base in FP8."""
    assert probe_findings(_PROBE.replace("MARKER", repr(_MARKER)), _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
