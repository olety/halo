"""The fused LoRA block on a tiny Muse Glimmer: the frozen projections packed side by side give back each weight bit for
bit and each projection's output from one GEMM; the gates refuse every model or run the block does not reproduce; one
log line per model counts what the layers run, and every call the block hands back warns; the installed block's
training step is the eager layer's bit for bit on CPU (also in bf16 under autocast), in every checkpointing-plan mode,
and within rounding with its Triton kernels under the interpreter."""

import copy
import functools
import logging

import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, inject_adapter_in_model
from torch import nn

from halo.models import fused_lora_block, gradient_checkpointing_plan
from halo.models.fused_lora_block import (
    FP8_SWITCH,
    MIN_TOKENS_SWITCH,
    PACKED_ATTENTION_PROJECTIONS,
    fused_decoder_layer_forward,
    install_fused_lora_blocks,
    pack_frozen_weights,
    packed_weight,
    unpack_frozen_weights,
)
from halo.models.gradient_checkpointing_plan import LayerCheckpointingMode, apply_checkpointing_policy
from tests.common.fused_lora_block_models import LAYERS, adapted, batch, glimmer, installed_pair, pair_findings
from tests.common.fused_lora_block_reference import fused_lora_block_refusal, split_packed_output
from tests.common.repo import probe_findings
from tests.common.tiny_models import TINY_DENSE_FAMILY, TINY_MUSE_GLIMMER_FAMILY, tiny_family_model

# The reference row's LoRA targets (scripts/benchmarks/reference/configs/muse-glimmer-30b-sft-lora-1gpu.yaml).
ROW_TARGETS = (
    r".*language_model\.layers\.\d+\.(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)|"
    r"mlp\.(gate_proj|up_proj|down_proj))"
)


def _glimmer(dtype=torch.float32):
    torch.manual_seed(0)
    return tiny_family_model(TINY_MUSE_GLIMMER_FAMILY).to(dtype)


def _adapted(model=None, **lora):
    model = model if model is not None else _glimmer()
    config = {"r": 8, "lora_alpha": 16, "lora_dropout": 0.05, "target_modules": ROW_TARGETS, **lora}
    return get_peft_model(model, LoraConfig(**config))


def _first_layer(model):
    return next(m for m in model.modules() if type(m).__name__ == "MuseGlimmerTextDecoderLayer")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "group", [PACKED_ATTENTION_PROJECTIONS, (("mlp", "gate_proj"), ("mlp", "up_proj"))], ids=["qkvg", "gate_up"]
)
def test_packed_weights_round_trip_and_one_gemm_gives_each_projection(group, dtype):
    layer = _first_layer(_glimmer(dtype))
    weights = [getattr(getattr(layer, module), name).weight for module, name in group]
    packed, widths = pack_frozen_weights(weights)
    assert packed.shape == (sum(w.shape[0] for w in weights), weights[0].shape[1]) and packed.is_contiguous()
    for unpacked, weight in zip(unpack_frozen_weights(packed, widths), weights, strict=True):
        assert torch.equal(unpacked, weight)
    x = torch.randn(2, 5, weights[0].shape[1], generator=torch.Generator().manual_seed(1)).to(dtype)
    outputs = split_packed_output(F.linear(x, packed), widths)
    tolerance = {"rtol": 1e-5, "atol": 1e-6} if dtype == torch.float32 else {"rtol": 1.6e-2, "atol": 1e-2}
    for output, weight in zip(outputs, weights, strict=True):
        torch.testing.assert_close(output, F.linear(x, weight), **tolerance)
        assert output.untyped_storage().data_ptr() == outputs[0].untyped_storage().data_ptr()  # views, no copy


def test_packing_refuses_weights_of_different_input_widths():
    with pytest.raises(ValueError, match="one input width"):
        pack_frozen_weights([torch.zeros(4, 8), torch.zeros(4, 6)])


def test_the_reference_recipe_passes_every_gate():
    assert fused_lora_block_refusal(_adapted(), use_liger_kernel=False, use_fp8=False) is None


def _set_norm_trainable(model):
    _first_layer(model).input_layernorm.weight.requires_grad_(True)
    return model


def _hook_mlp(model):
    _first_layer(model).mlp.register_forward_pre_hook(lambda module, args: None)
    return model


def _patch_up_proj_forward(model):
    base = _first_layer(model).mlp.up_proj.get_base_layer()
    base.forward = base.forward
    return model


def _subclass_attention(model):
    attn = _first_layer(model).self_attn
    attn.__class__ = type("PatchedAttention", (type(attn),), {})
    return model


@pytest.mark.parametrize(
    ("build", "flags", "reason"),
    [
        (lambda: _adapted(), {"use_fp8": True}, "FP8 is not built"),
        (lambda: _adapted(), {"use_liger_kernel": True}, "Liger"),
        (lambda: _adapted(tiny_family_model(TINY_DENSE_FAMILY), target_modules=["q_proj"]), {}, "text model type"),
        (lambda: _glimmer(), {}, "not a PEFT LoRA Linear"),
        (
            lambda: _adapted(target_modules=ROW_TARGETS.replace("|down_proj", "")),
            {},
            "mlp.down_proj is torch.nn.modules.linear.Linear",
        ),
        (
            lambda: _adapted(target_modules=ROW_TARGETS.replace("o_proj)", "o_proj|gate_proj)")),
            {},
            "self_attn.gate_proj is peft.tuners.lora.layer.Linear, not a plain nn.Linear",
        ),
        (lambda: _adapted(use_dora=True), {}, "LoRA variant"),
        (lambda: _adapted(lora_dropout=0.0), {}, None),
        (lambda: _set_norm_trainable(_adapted()), {}, "trains base parameters"),
        (lambda: _hook_mlp(_adapted()), {}, "a hook or an instance forward"),
        (lambda: _patch_up_proj_forward(_adapted()), {}, "a hook or an instance forward"),
        (lambda: _subclass_attention(_adapted()), {}, "self_attn is not a MuseGlimmerTextAttention"),
        (
            lambda: _adapted(tiny_family_model(TINY_MUSE_GLIMMER_FAMILY, overrides={"head_dim": 12})),
            {},
            "power-of-two head",
        ),
    ],
    ids=[
        "fp8",
        "liger",
        "qwen3",
        "no-adapter",
        "no-down-proj",
        "adapted-attention-gate",
        "dora",
        "no-dropout",
        "trainable-norm",
        "hooked-mlp",
        "instance-forward",
        "attention-subclass",
        "head-dim-12",
    ],
)
def test_the_gates_refuse_what_the_block_does_not_reproduce(build, flags, reason):
    found = fused_lora_block_refusal(build(), **{"use_liger_kernel": False, "use_fp8": False, **flags})
    if reason is None:
        assert found is None
    else:
        assert found is not None and reason in found, found


# --- the installed block -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("install_before_adapters", [True, False], ids=["before-adapters", "after-adapters"])
def test_the_installed_block_is_the_eager_layer_bit_for_bit(install_before_adapters):
    """On CPU the block runs the eager chains: loss and every adapter gradient equal the PEFT-wrapped model's bit for
    bit, LoRA dropout live (the same masks from the same RNG stream), RoPE and NoPE layers both run."""
    reference, fused = installed_pair(install_before_adapters=install_before_adapters)
    assert pair_findings(reference, fused, rtol=0, atol=0) == []


def test_the_block_is_the_eager_layer_bit_for_bit_in_bf16_under_autocast():
    """The row's own case: a bf16 model, PEFT's fp32 adapters, the forward under bf16 autocast (the trainer's bf16
    mixed precision), so each adapter's product comes back in bf16 and the LoRA sum takes its bf16 branch."""
    reference, fused = installed_pair(dtype=torch.bfloat16)
    assert {p.dtype for n, p in fused.named_parameters() if "lora_" in n} == {torch.float32}
    assert pair_findings(reference, fused, rtol=0, atol=0, autocast=torch.bfloat16) == []


def _census(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("Fused LoRA block:")]


def test_one_line_per_model_counts_what_the_layers_run(caplog):
    caplog.set_level(logging.INFO, logger="halo.models.fused_lora_block")
    reference, fused = installed_pair()
    assert pair_findings(reference, fused, rtol=0, atol=0) == []
    assert _census(caplog) == [
        "Fused LoRA block: 4 of 4 text decoder layers fused, 0 of them with q, k, v and the attention gate packed, "
        "0 refused. Triton kernels off, adapters torch.float32, autocast off."
    ]


def test_a_forward_before_the_adapters_wrap_does_not_keep_the_layers_refused(caplog):
    """A forward between install and PEFT's wrapping refuses every layer (no adapter yet), and says so; once wrapped,
    each layer checks again and the step is the eager one bit for bit."""
    caplog.set_level(logging.INFO, logger="halo.models.fused_lora_block")
    reference = adapted(glimmer())
    model = glimmer()
    assert install_fused_lora_blocks(model, use_liger_kernel=False) is None
    with torch.no_grad():
        model(input_ids=batch(reference)[0], use_cache=False)
    fused = adapted(model)
    fused.load_state_dict(reference.state_dict())
    reference.train(), fused.train()
    assert pair_findings(reference, fused, rtol=0, atol=0) == []
    first, second = _census(caplog)
    assert first.startswith("Fused LoRA block: 0 of 4 text decoder layers fused") and "not a PEFT LoRA Linear" in first
    assert second.startswith("Fused LoRA block: 4 of 4 text decoder layers fused")


def test_a_call_with_a_cache_runs_the_layers_own_forward_and_warns_once(caplog):
    caplog.set_level(logging.INFO, logger="halo.models.fused_lora_block")
    reference, fused = installed_pair()
    ids = batch(reference)[0]
    with torch.no_grad():
        expected = reference.eval()(input_ids=ids, use_cache=True).logits
        for _ in range(2):
            assert torch.equal(fused.eval()(input_ids=ids, use_cache=True).logits, expected)
    warnings = [r.getMessage() for r in caplog.records if "hands calls with a cache" in r.getMessage()]
    assert len(warnings) == 1


def test_the_rows_own_case_is_the_eager_layer_bit_for_bit():
    """The official row: a bf16 model, its adapters cast to bf16 as Halo's trainer casts them before the first step,
    the forward under bf16 autocast (the trainer's mixed precision)."""
    reference, fused = installed_pair(dtype=torch.bfloat16, adapter_dtype=torch.bfloat16)
    assert {p.dtype for n, p in fused.named_parameters() if "lora_" in n} == {torch.bfloat16}
    assert pair_findings(reference, fused, rtol=0, atol=0, autocast=torch.bfloat16) == []


def test_the_bit_for_bit_check_fails_its_negative_control():
    reference, fused = installed_pair()
    with torch.no_grad():
        next(p for n, p in fused.named_parameters() if "lora_B" in n).add_(1e-3)
    assert pair_findings(reference, fused, rtol=0, atol=0)


def test_the_block_runs_under_the_plans_selective_modes_bit_for_bit(monkeypatch):
    """Every mode of the checkpointing plan around the block, its matmul outputs kept by the plan's own policy (the
    width floor lowered so the tiny widths qualify): the same loss and gradients as the eager model in the same modes."""
    monkeypatch.setattr(gradient_checkpointing_plan, "SELECTIVE_MIN_WIDTH", 8)
    reference, fused = installed_pair()
    modes = [mode.value for mode in LayerCheckpointingMode]  # one layer in each mode
    for model in (reference, fused):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        assert apply_checkpointing_policy(model, modes) == len(modes) - 1
    assert pair_findings(reference, fused, rtol=0, atol=0) == []


def _bytes_kept_outside_checkpoints(model) -> int:
    """What one training forward hands autograd to keep, outside the checkpoints (a checkpoint keeps its own)."""
    ids, labels = batch(model)
    kept = 0

    def pack(tensor):
        nonlocal kept
        kept += tensor.numel() * tensor.element_size()
        return tensor

    model.zero_grad(set_to_none=True)
    torch.manual_seed(4)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        loss = model(input_ids=ids, labels=labels, use_cache=False).loss
    loss.backward()
    return kept


def test_a_checkpointed_block_keeps_only_what_the_checkpointed_eager_layer_keeps():
    """Gradient checkpointing wraps the block's layers as it wraps the eager ones: one training forward keeps the same
    bytes outside the checkpoints, with the same loss and gradients. The negative control is the block's forward set on
    each instance, as the first install set it: transformers checkpoints only through the class's forward, so those
    layers run unchecked and keep every activation (the 16k-token out-of-memory of the first GPU parity run)."""
    reference, fused = installed_pair()
    for model in (reference, fused):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    expected = _bytes_kept_outside_checkpoints(reference)
    assert _bytes_kept_outside_checkpoints(fused) == expected
    assert pair_findings(reference, fused, rtol=0, atol=0) == []
    layers = [m for m in fused.modules() if type(m).__name__ == "MuseGlimmerTextDecoderLayer"]
    assert layers
    for layer in layers:
        fallback = functools.partial(type(layer).forward, layer)
        layer.forward = functools.partial(fused_decoder_layer_forward, layer, fallback)
    assert _bytes_kept_outside_checkpoints(fused) > 2 * expected


def _adamw_trajectory(model, steps: int) -> list[tuple[float, float]]:
    """``steps`` training steps as the row runs them (AdamW at the row's 1e-4, gradients clipped to norm 1.0), each on
    its own batch from the same RNG state: every step's loss and gradient norm before clipping."""
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.0)
    trajectory = []
    for step in range(steps):
        generator = torch.Generator().manual_seed(10 + step)
        ids = torch.randint(1, model.config.get_text_config().vocab_size, (2, 12), generator=generator)
        optimizer.zero_grad(set_to_none=True)
        torch.manual_seed(20 + step)
        loss = model(input_ids=ids, labels=ids.clone(), use_cache=False).loss
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        trajectory.append((loss.item(), norm.item()))
    return trajectory


def test_seven_clipped_adamw_steps_give_the_eager_models_losses_and_gradient_norms_bit_for_bit():
    """Seven steps of the row's optimizer: the block's loss and gradient norm equal the eager model's at every step, so
    a gradient-norm difference between GPU legs after step 1 is rounding grown by Adam (its first steps move each weight
    by about the learning rate whatever the gradient's size), not the block's arithmetic. lora_B starts at zero, as in the
    row, so step 1 trains lora_B alone."""
    reference, fused = installed_pair()
    with torch.no_grad():
        for model in (reference, fused):
            for name, parameter in model.named_parameters():
                if "lora_B" in name:
                    parameter.zero_()
    expected = _adamw_trajectory(reference, 7)
    assert _adamw_trajectory(fused, 7) == expected
    assert len({norm for _, norm in expected}) > 1


def test_installing_packs_the_attention_inputs_into_one_storage():
    reference, fused = installed_pair()
    reference_layers = [m for m in reference.modules() if type(m).__name__ == "MuseGlimmerTextDecoderLayer"]
    fused_layers = [m for m in fused.modules() if type(m).__name__ == "MuseGlimmerTextDecoderLayer"]
    for expected_layer, layer in zip(reference_layers, fused_layers, strict=True):
        weights = [_base(layer, path).weight for path in PACKED_ATTENTION_PROJECTIONS]
        packed = packed_weight(weights)
        assert packed is not None and packed.shape == (sum(w.shape[0] for w in weights), weights[0].shape[1])
        expected = torch.cat([_base(expected_layer, path).weight for path in PACKED_ATTENTION_PROJECTIONS])
        assert torch.equal(packed, expected)
        assert not any(w.requires_grad for w in weights)
    # Separate storages (as after a `.to()` that copies) are not one packed matrix.
    assert packed_weight([w.clone() for w in weights]) is None


def _base(layer, path):
    module = getattr(getattr(layer, path[0]), path[1])
    return module.get_base_layer() if hasattr(module, "get_base_layer") else module


def test_a_layer_the_gates_refuse_keeps_its_own_forward():
    """DoRA adapters: every layer refuses at its first call and runs its own forward, so the step is the eager one."""
    reference = adapted(glimmer(), use_dora=True)
    model = glimmer()
    assert install_fused_lora_blocks(model, use_liger_kernel=False) is None
    fused = adapted(model, use_dora=True)
    fused.load_state_dict(reference.state_dict())
    reference.train(), fused.train()
    assert pair_findings(reference, fused, rtol=0, atol=0) == []
    refusals = {getattr(m, "_halo_fused_lora_block_refusal", None) for m in fused.modules()
                if type(m).__name__ == "MuseGlimmerTextDecoderLayer"}  # fmt: skip
    assert len(refusals) == 1 and "LoRA variant" in refusals.pop()


def test_the_block_installs_on_glimmer_only_and_without_fp8_or_liger():
    assert "text model type" in install_fused_lora_blocks(tiny_family_model(TINY_DENSE_FAMILY), use_liger_kernel=False)
    assert "FP8" in install_fused_lora_blocks(glimmer(), use_liger_kernel=False, use_fp8=True)
    assert "Liger" in install_fused_lora_blocks(glimmer(), use_liger_kernel=True)


# --- the LoRA term: base + scaling * lora_B(lora_A(x)) as one addmm, the scaling the alpha of every GEMM -------------

# rsLoRA's 16 / sqrt(8): not a power of two, so a scaling applied to a rounded bf16 product rounds a second time.
RSLORA_SCALING = 16 / 8**0.5
LORA_TERM_GRADIENTS = ("h", "x", "lora_A", "lora_B")


def _lora_term_case(scaling: float):
    """A bf16 adapted projection at the row's rank, lora_B non-zero, its term about the base output's size; an input of
    512 tokens and an output gradient."""
    generator = torch.Generator().manual_seed(5)
    config = LoraConfig(r=64, lora_alpha=128, lora_dropout=0.0, target_modules=["0"])
    module = inject_adapter_in_model(config, nn.Sequential(nn.Linear(256, 384, bias=False)))[0]
    module.scaling["default"] = scaling
    with torch.no_grad():
        module.get_base_layer().weight.copy_(torch.randn(384, 256, generator=generator) / 16)
        module.lora_A["default"].weight.copy_(torch.randn(64, 256, generator=generator) / 16)
        module.lora_B["default"].weight.copy_(torch.randn(384, 64, generator=generator) * 0.02)
    x, grad = torch.randn(4, 128, 256, generator=generator), torch.randn(4, 128, 384, generator=generator)
    return module.to(torch.bfloat16), x.to(torch.bfloat16), grad.to(torch.bfloat16)


def _lora_term_leg(module, x, grad, kernels: bool, monkeypatch) -> dict[str, torch.Tensor]:
    """The projection's output over ``x`` and its gradients (``h``: lora_A's output) for ``grad``, with the block's
    kernel path (the addmm term) or PEFT's eager chain."""
    monkeypatch.setattr(fused_lora_block, "kernels_apply", lambda _t: kernels)
    module, x = copy.deepcopy(module), x.detach().clone().requires_grad_(True)
    ranks = []
    module.lora_A["default"].register_forward_hook(lambda _m, _i, h: h.retain_grad() or ranks.append(h))
    out = fused_lora_block._adapted_linear(module, x)
    out.backward(grad)
    lora_a, lora_b = module.lora_A["default"].weight, module.lora_B["default"].weight
    return {"out": out.detach(), "h": ranks[0].grad, "x": x.grad, "lora_A": lora_a.grad, "lora_B": lora_b.grad}


def _lora_term_errors(scaling: float, monkeypatch) -> dict[str, tuple[float, float]]:
    """Per tensor, the largest distance of the addmm term's and of the eager chain's from the fp64 chain."""
    module, x, grad = _lora_term_case(scaling)
    fused = _lora_term_leg(module, x, grad, True, monkeypatch)
    eager = _lora_term_leg(module, x, grad, False, monkeypatch)
    truth = _lora_term_leg(copy.deepcopy(module).double(), x.double(), grad.double(), False, monkeypatch)
    return {
        name: tuple((leg[name].double() - want).abs().max().item() for leg in (fused, eager))
        for name, want in truth.items()
    }


def _autograds_addmm_term(base, h, lora_b, scaling):
    """The term with autograd's own addmm backward, which scales each rank-wide product after rounding it."""
    return torch.addmm(base, h, lora_b.t(), alpha=scaling)


@pytest.mark.parametrize("scaling", [2.0, RSLORA_SCALING], ids=["row-scaling", "rslora-scaling"])
def test_the_lora_term_is_within_eagers_error_from_fp64(scaling, monkeypatch):
    """The addmm term's output and its input, lora_A and lora_B gradients each at most 1.25x the eager chain's largest
    distance from fp64, at the row's scaling and at one that is not a power of two."""
    errors = _lora_term_errors(scaling, monkeypatch)
    assert errors.keys() == {"out", *LORA_TERM_GRADIENTS}
    for name, (fused, eager) in errors.items():
        assert 0 < fused <= 1.25 * eager, f"{name}: {fused:.3g} from fp64, eager {eager:.3g}"


def test_the_bound_fails_autograds_addmm_backward_at_a_scaling_not_a_power_of_two(monkeypatch):
    """The negative control: with autograd's own addmm backward, at rsLoRA's scaling the rank-wide gradients leave the
    bound above."""
    monkeypatch.setattr(fused_lora_block._LoRATerm, "apply", _autograds_addmm_term)
    errors = _lora_term_errors(RSLORA_SCALING, monkeypatch)
    assert any(errors[name][0] > 1.25 * errors[name][1] for name in ("h", "lora_B")), errors


def test_at_the_rows_scaling_the_lora_terms_alpha_changes_no_bit(monkeypatch):
    """At scaling 2 a scaling commutes with rounding: the output and every gradient equal, bit for bit, autograd's own
    addmm backward's, and the gradients equal PEFT's eager chain's."""
    module, x, grad = _lora_term_case(2.0)
    fused = _lora_term_leg(module, x, grad, True, monkeypatch)
    eager = _lora_term_leg(module, x, grad, False, monkeypatch)
    monkeypatch.setattr(fused_lora_block._LoRATerm, "apply", _autograds_addmm_term)
    autograds = _lora_term_leg(module, x, grad, True, monkeypatch)
    for name, value in fused.items():
        assert torch.equal(value, autograds[name]), name
    for name in LORA_TERM_GRADIENTS:
        assert torch.equal(fused[name], eager[name]), name


_MARKER = "FUSED_BLOCK_MISMATCHES:"
_PROBE = """
import copy
import logging
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels.fused_lora_block import kernels_apply
from tests.common.fused_lora_block_models import installed_pair, loss_and_grads, batch, pair_findings
messages = []
handler = logging.Handler()
handler.emit = lambda record: messages.append(record.getMessage())
logging.getLogger("halo.models.fused_lora_block").addHandler(handler)
logging.getLogger("halo.models.fused_lora_block").setLevel(logging.INFO)
findings = [] if kernels_apply(torch.zeros(1)) else ["the kernels do not apply under the interpreter"]
reference, fused = installed_pair()
findings += pair_findings(reference, fused, rtol=2e-4, atol=1e-5)
census = "Fused LoRA block: 4 of 4 text decoder layers fused, 4 of them with q, k, v and the attention gate packed"
if not any(m.startswith(census) and "Triton kernels on" in m for m in messages):
    findings.append(f"census: {messages}")
# In bf16 the interpreter casts fp32 to bf16 by truncation (Triton on CUDA rounds to nearest even), so the kernels'
# gradients are held to eager's own distance from an fp32 step on the same weights: at most twice it, as truncation's
# error bound is twice rounding's.
def bf16_findings(label, reference, fused):
    ids, labels = batch(reference)
    truth_loss, truth = loss_and_grads(copy.deepcopy(reference).float(), ids, labels)
    eager_loss, eager = loss_and_grads(reference, ids, labels, torch.bfloat16)
    loss, grads = loss_and_grads(fused, ids, labels, torch.bfloat16)

    def distance(found):
        return (sum((found[n] - truth[n]).double().norm() ** 2 for n in truth) / sum(t.double().norm() ** 2 for t in truth.values())).sqrt().item()

    if grads.keys() != truth.keys() or abs(loss - truth_loss) > 1e-3 * abs(truth_loss) or distance(grads) > 2 * distance(eager):
        return [f"{label}: loss {loss.item()} vs {truth_loss.item()}, {distance(grads):.3g} vs eager {distance(eager):.3g}"]
    return []


# The row's case: bf16 base, bf16 adapters (the trainer's cast), bf16 autocast: each adapter's term is one addmm, and
# no lora_B module runs, so no [tokens, out] product is held.
lora_b_calls = []
linear_forward = torch.nn.Linear.forward
torch.nn.Linear.forward = lambda self, x: lora_b_calls.append(self) or linear_forward(self, x)
reference, fused = installed_pair(dtype=torch.bfloat16, adapter_dtype=torch.bfloat16)
lora_b = {id(m) for n, m in fused.named_modules() if n.endswith("lora_B.default")}
findings += bf16_findings("bf16 base and adapters under autocast", reference, fused)
torch.nn.Linear.forward = linear_forward
if not lora_b or any(id(m) in lora_b for m in lora_b_calls):
    findings.append(f"lora_B ran as a module {sum(id(m) in lora_b for m in lora_b_calls)} times")
if not any(m.startswith(census) and "autocast torch.bfloat16" in m for m in messages):
    findings.append(f"census under autocast: {messages[-1:]}")
# An fp32 base under bf16 autocast: the packed input gradient would mix dtypes outside autocast, so the layers run
# unpacked (the census says 0 packed).
findings += bf16_findings("fp32 base under autocast", *installed_pair())
if not any("0 of them with q, k, v" in m and "autocast torch.bfloat16" in m for m in messages):
    findings.append(f"fp32 base under autocast census: {messages[-1:]}")
# Each weight given its own storage (as a copying .to() would): the layers run unpacked, and say so once.
fused = installed_pair(dtype=torch.bfloat16)[1]
loss_and_grads(fused, *batch(fused), torch.bfloat16)  # packed at the first call
with torch.no_grad():
    for parameter in fused.parameters():
        parameter.data = parameter.data.clone()
loss_and_grads(fused, *batch(fused), torch.bfloat16)
if sum("lost its packed" in m for m in messages) != 1:
    findings.append(f"packing lost: {messages[-2:]}")
print(MARKER + "|".join(findings))
"""


def test_the_block_with_its_kernels_matches_the_eager_layer_under_the_interpreter():
    """Every kernel the block launches (norms, QK norm + RoPE, the sigmoid gate, the LoRA sums, the packed input
    gradient) under Triton's interpreter in a fresh process: loss and gradients within fp32 rounding of eager's, and
    within bf16 rounding for a bf16 model under autocast; the census counts every layer fused and packed, and a layer
    whose weights lost their shared storage warns once."""
    assert probe_findings(_PROBE.replace("MARKER", repr(_MARKER)), _MARKER) == []


def _storages(model: torch.nn.Module) -> int:
    return len({parameter.untyped_storage().data_ptr() for parameter in model.parameters()})


def test_a_run_under_the_token_floor_keeps_every_layer_as_it_was(monkeypatch):
    """Under HALO_FUSED_LORA_BLOCK_MIN_TOKENS (2048 by default) the install does nothing, also with the FP8 switch on:
    each layer keeps its own forward and its own weights (none packed, none quantized), and the step is the eager
    model's bit for bit."""
    monkeypatch.delenv(MIN_TOKENS_SWITCH, raising=False)
    monkeypatch.setenv(FP8_SWITCH, "1")
    model = glimmer()
    reason = install_fused_lora_blocks(model, use_liger_kernel=False, tokens_per_forward=1024)
    assert reason == (
        f"the run's 1024 tokens per forward (max_length x per-device batch) are under {MIN_TOKENS_SWITCH}=2048, "
        "where the host bounds the step"
    )
    assert not any(hasattr(module, "_halo_fused_lora_block") for module in model.modules())
    assert _storages(model) == len(list(model.parameters()))
    fused, reference = adapted(model).train(), adapted().train()
    assert pair_findings(reference, fused, rtol=0, atol=0) == []
    assert not any(hasattr(module, "_halo_fused_lora_block_fp8_mode") for module in fused.modules())
    assert all(parameter.numel() > 0 for parameter in fused.parameters())


@pytest.mark.parametrize(("tokens", "floor"), [(2048, None), (1024, "0")], ids=["at_the_floor", "no_floor"])
def test_a_run_at_the_token_floor_or_with_no_floor_installs_the_block(monkeypatch, tokens, floor):
    """At the floor, or with HALO_FUSED_LORA_BLOCK_MIN_TOKENS=0 at any size, every layer gets the block and its packed
    attention input weights."""
    if floor is None:
        monkeypatch.delenv(MIN_TOKENS_SWITCH, raising=False)
    else:
        monkeypatch.setenv(MIN_TOKENS_SWITCH, floor)
    model = glimmer()
    assert install_fused_lora_blocks(model, use_liger_kernel=False, tokens_per_forward=tokens) is None
    assert sum(bool(getattr(module, "_halo_fused_lora_block", False)) for module in model.modules()) == LAYERS
    assert _storages(model) < len(list(model.parameters()))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
