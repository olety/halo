"""``install_chunked_head_loss``: a labelled training forward scores its loss over the head's logits of the supervised
rows in row chunks, equal to the model's own loss, gradients and token accuracy, projects each supervised row once and
no other, and never more rows than a chunk, and reads nothing back to the host after the backbone's forward; every
other call is the model's own, and a model outside the audited plain-loss types keeps its forward."""

import copy

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from halo.kernels import fused_chunked_ce, logprobs
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, cross_entropy_sum
from halo.models import chunked_head_loss, micro_batch_dropout
from halo.models.chunked_head_loss import install_chunked_head_loss
from halo.models.head_transform import resolve_head_transform
from halo.models.introspection.module_tree import hidden_state_backbone
from tests.common.fused_lora_block_models import adapted, glimmer
from tests.common.tiny_models import TINY_DENSE_FAMILY, TINY_MUSE_GLIMMER_FAMILY, tiny_family_model

FAMILIES = {"qwen3": TINY_DENSE_FAMILY, "muse_glimmer": TINY_MUSE_GLIMMER_FAMILY}
CHUNK_ROWS = 5


def _model(family: str):
    """A LoRA run's shape: the head is frozen, as the chunks require."""
    torch.manual_seed(0)
    model = tiny_family_model(FAMILIES[family]).train()
    model.get_output_embeddings().requires_grad_(False)
    return model


def _batch(model, rows: int = 2, length: int = 24):
    generator = torch.Generator().manual_seed(1)
    ids = torch.randint(1, model.config.get_text_config().vocab_size, (rows, length), generator=generator)
    labels = ids.clone()
    labels[:, : length // 3] = LABEL_IGNORE_INDEX  # an unsupervised prompt
    supervised = (labels[:, 1:] != LABEL_IGNORE_INDEX).sum()
    return ids, labels, supervised


def _loss_and_grads(model, ids, labels, num_items, loss_weight=1.0):
    model.zero_grad(set_to_none=True)
    extra = {} if num_items is None else {"num_items_in_batch": num_items}
    outputs = model(input_ids=ids, labels=labels, use_cache=False, **extra)
    (outputs.loss * loss_weight).backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    return outputs, grads


@pytest.mark.parametrize("loss_weight", [1.0, 0.3], ids=["unit-gradient", "rescaled-gradient"])
@pytest.mark.parametrize("given_count", [True, False], ids=["sum-over-count", "mean"])
@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_the_chunked_loss_is_the_models_own_loss_and_gradients(family, given_count, loss_weight, monkeypatch):
    """Five rows per chunk, so the loss crosses several chunks and no head call projects more rows than one chunk;
    the head projects each supervised row once, besides the backbone forward's one position per sequence. The Glimmer
    composite scales and softcaps its logits, which the chunks apply as its forward does. A loss gradient other than
    one (gradient accumulation's) rescales the gradient taken in the forward."""
    reference, chunked = _model(family), _model(family)
    ids, labels, supervised = _batch(reference)
    num_items = supervised if given_count else None
    expected, expected_grads = _loss_and_grads(reference, ids, labels, num_items, loss_weight)
    monkeypatch.setattr(logprobs, "LOGIT_CHUNK_ELEMENTS", CHUNK_ROWS * reference.config.get_text_config().vocab_size)
    assert install_chunked_head_loss(chunked, max_micro_batch_rows=None)
    rows = []

    def count_rows(_module, inputs, _output) -> None:
        rows.append(inputs[0].shape[:-1].numel())

    chunked.get_output_embeddings().register_forward_hook(count_rows)
    outputs, grads = _loss_and_grads(chunked, ids, labels, num_items, loss_weight)
    assert max(rows) <= CHUNK_ROWS and sum(rows) == supervised + ids.size(0)
    torch.testing.assert_close(outputs.loss, expected.loss, rtol=1e-5, atol=1e-6)
    assert grads and grads.keys() == expected_grads.keys()
    for name, grad in grads.items():
        torch.testing.assert_close(grad, expected_grads[name], rtol=1e-4, atol=1e-6, msg=name)
    assert outputs.logits is None
    targets = labels[:, 1:]
    hits = (expected.logits[:, :-1].argmax(dim=-1) == targets) & (targets != LABEL_IGNORE_INDEX)
    torch.testing.assert_close(outputs.token_accuracy, hits.sum() / supervised)
    # A field, so Accelerate's rebuild from the output's items and torch's pytree rebuild keep it.
    assert type(outputs)(dict(outputs.items())).token_accuracy is outputs.token_accuracy
    assert torch.utils._pytree.tree_map(lambda tensor: tensor, outputs).token_accuracy is outputs.token_accuracy


def test_the_rows_case_gradient_taken_in_the_forward_is_autograds_own_bit_for_bit():
    """The row's case, a bf16 model under bf16 autocast with a unit loss gradient: the loss and the hidden state's
    gradient taken in the forward with 1 / count equal, to the bit, autograd's through the same rows' loss / count."""
    model = _model("muse_glimmer").to(torch.bfloat16)
    head, transform = model.get_output_embeddings(), resolve_head_transform(model)
    text = model.config.get_text_config()
    generator = torch.Generator().manual_seed(2)
    targets = torch.randint(0, text.vocab_size, (12,), generator=generator)
    targets[::3] = LABEL_IGNORE_INDEX
    rows = (targets != LABEL_IGNORE_INDEX).nonzero().squeeze(1)
    hidden = torch.randn(12, text.hidden_size, generator=generator).to(torch.bfloat16)
    expected_hidden, hidden = hidden.clone().requires_grad_(), hidden.requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        part = expected_hidden.index_select(0, rows)
        expected = cross_entropy_sum(transform.project(head, part), targets[rows]) / rows.numel()
        scale = torch.ones(()) / rows.numel()
        loss_sum, _ = chunked_head_loss._SupervisedHeadLoss.apply(hidden, rows, targets[rows], scale, head, transform)
        loss = loss_sum / rows.numel()
    expected.backward()
    loss.backward()
    assert torch.equal(loss, expected) and torch.equal(hidden.grad, expected_hidden.grad)
    assert not hidden.grad[::3].any()


def _rows_by_data(supervised, *, size):
    """nonzero's rows, sized by the data: a sync on CUDA."""
    return supervised.nonzero()


def _installed(family: str, monkeypatch):
    model = _model(family)
    monkeypatch.setattr(logprobs, "LOGIT_CHUNK_ELEMENTS", CHUNK_ROWS * model.config.get_text_config().vocab_size)
    assert install_chunked_head_loss(model, max_micro_batch_rows=None)
    return model


@pytest.mark.parametrize("given_count", [True, False], ids=["sum-over-count", "mean"])
@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_the_rows_sized_by_the_count_give_nonzeros_loss_and_gradients_bit_for_bit(family, given_count, monkeypatch):
    """The rows found from the count read ahead of the backbone are nonzero's: the loss, the token accuracy and every
    gradient equal, bit for bit, the same step's with nonzero finding the rows after the backbone."""
    model = _installed(family, monkeypatch)
    ids, labels, supervised = _batch(model)
    num_items = supervised if given_count else None
    outputs, grads = _loss_and_grads(model, ids, labels, num_items)
    with monkeypatch.context() as patched:
        patched.setattr(torch, "nonzero_static", _rows_by_data)
        expected, expected_grads = _loss_and_grads(model, ids, labels, num_items)
    assert torch.equal(outputs.loss, expected.loss) and torch.equal(outputs.token_accuracy, expected.token_accuracy)
    assert grads and grads.keys() == expected_grads.keys()
    for name, grad in grads.items():
        assert torch.equal(grad, expected_grads[name]), name


class _HostReads(TorchDispatchMode):
    """After the backbone's forward (phase ``head``): every op that reads a tensor's data back to the host or sizes its
    output by that data, each a sync on CUDA, unless the value read was made before the backbone's forward began."""

    SIZED_BY_DATA = (torch.ops.aten.nonzero.default, torch.ops.aten.masked_select.default)

    def __init__(self):
        super().__init__()
        self.phase, self.made_before_backbone, self.found, self.head_ops = "before", [], [], 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if self.phase == "before":
            leaves = torch.utils._pytree.tree_leaves(out)
            self.made_before_backbone += [t for t in leaves if isinstance(t, torch.Tensor)]
        elif self.phase == "head":
            self.head_ops += 1
            masks = func is torch.ops.aten.index.Tensor and any(
                i is not None and i.dtype in (torch.bool, torch.uint8) for i in args[1]
            )
            if func is torch.ops.aten._local_scalar_dense.default:
                if not any(args[0] is t for t in self.made_before_backbone):
                    self.found.append(str(func))
            elif func in self.SIZED_BY_DATA or masks:
                self.found.append(str(func))
        return out


def _host_reads_after_backbone(model, ids, labels, num_items, monkeypatch) -> list[str]:
    reads, tolist = _HostReads(), torch.Tensor.tolist

    def recorded_tolist(tensor):
        if reads.phase == "head":
            reads.found.append("tolist")
        return tolist(tensor)

    def set_phase(phase):
        return lambda *_args: setattr(reads, "phase", phase)

    backbone = hidden_state_backbone(model)
    hooks = [
        backbone.register_forward_pre_hook(set_phase("backbone")),
        backbone.register_forward_hook(set_phase("head")),
    ]
    try:
        with monkeypatch.context() as patched, reads:
            patched.setattr(torch.Tensor, "tolist", recorded_tolist)
            model(input_ids=ids, labels=labels, use_cache=False, num_items_in_batch=num_items)
    finally:
        for hook in hooks:
            hook.remove()
    assert reads.phase == "head" and reads.head_ops > 0  # the check saw the head
    return reads.found


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_after_the_backbone_the_head_reads_back_nothing_its_forward_made(family, monkeypatch):
    """A host read of a CUDA tensor waits for every op queued before it. After the backbone's forward is queued, the
    head reads back only the supervised count, made before the backbone began, and sizes nothing by data (no nonzero,
    boolean-mask index, masked_select or tolist), so the host never waits for the backbone's forward. With nonzero
    finding the rows, the check finds it."""
    model = _installed(family, monkeypatch)
    ids, labels, supervised = _batch(model)
    assert _host_reads_after_backbone(model, ids, labels, supervised, monkeypatch) == []
    with monkeypatch.context() as patched:
        patched.setattr(torch, "nonzero_static", _rows_by_data)
        found = _host_reads_after_backbone(model, ids, labels, supervised, monkeypatch)
    assert found == ["aten.nonzero.default"], found


def test_a_run_whose_micro_batch_cannot_fill_the_chunk_floor_keeps_its_forward(monkeypatch):
    """One run, one head path: a micro-batch bound one row short of MIN_LOGIT_CHUNKS chunks keeps the model's own
    forward; at the floor, or with no bound known, the chunks are installed."""
    model = _model("muse_glimmer")
    monkeypatch.setattr(logprobs, "LOGIT_CHUNK_ELEMENTS", CHUNK_ROWS * model.config.get_text_config().vocab_size)
    floor = chunked_head_loss.MIN_LOGIT_CHUNKS * CHUNK_ROWS
    forward = model.forward
    assert not install_chunked_head_loss(model, max_micro_batch_rows=floor - 1)
    assert model.forward == forward
    assert install_chunked_head_loss(model, max_micro_batch_rows=floor)
    assert install_chunked_head_loss(_model("qwen3"), max_micro_batch_rows=None)
    # Installed, every labelled training forward takes the chunks, under the floor and within one chunk too.
    for length in (CHUNK_ROWS, floor - 1, floor):
        ids, labels, _ = _batch(model, rows=1, length=length)
        with torch.no_grad():
            assert model(input_ids=ids, labels=labels, use_cache=False).logits is None, length


def test_every_other_call_is_the_models_own_forward():
    reference, chunked = _model("muse_glimmer"), _model("muse_glimmer")
    for _ in range(2):  # the second install wraps nothing
        assert install_chunked_head_loss(chunked, max_micro_batch_rows=None)
    assert getattr(chunked.forward.args[1], "func", None) is not chunked_head_loss._chunked_loss_forward
    ids, labels, _ = _batch(reference)
    with torch.no_grad():
        no_labels = reference(input_ids=ids, use_cache=False).logits
        assert torch.equal(chunked(input_ids=ids, use_cache=False).logits, no_labels)
        assert torch.equal(chunked(ids, use_cache=False).logits, no_labels)
        trained = reference(input_ids=ids, labels=labels, use_cache=False)
        assert torch.equal(chunked(ids, labels=labels, use_cache=False).logits, trained.logits)
        as_tuple = chunked(input_ids=ids, labels=labels, use_cache=False, return_dict=False)
        assert torch.equal(as_tuple[0], trained.loss) and torch.equal(as_tuple[1], trained.logits)
        chunked.get_output_embeddings().requires_grad_(True)
        assert torch.equal(chunked(input_ids=ids, labels=labels, use_cache=False).logits, trained.logits)
        chunked.get_output_embeddings().requires_grad_(False)
        reference.eval()
        chunked.eval()
        evaluated = reference(input_ids=ids, labels=labels, use_cache=False)
        outputs = chunked(input_ids=ids, labels=labels, use_cache=False)
    assert torch.equal(outputs.logits, evaluated.logits) and torch.equal(outputs.loss, evaluated.loss)


def test_a_model_outside_the_plain_loss_types_or_with_its_own_loss_keeps_its_forward():
    torch.manual_seed(0)
    config = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        num_experts=4,
        num_experts_per_tok=2,
    )
    moe = Qwen3MoeForCausalLM(config)
    forward = moe.forward
    assert not install_chunked_head_loss(moe, max_micro_batch_rows=None)
    assert moe.forward == forward
    dense = _model("qwen3")
    dense.loss_function = lambda *args, **kwargs: None
    assert not install_chunked_head_loss(dense, max_micro_batch_rows=None)
    assert getattr(dense.forward, "func", None) is not chunked_head_loss._chunked_loss_forward


def _backbone_rows(model) -> list[int]:
    """The rows of every backbone forward ``model`` runs from here on."""
    seen = []

    def record(_module, _inputs, output) -> None:
        seen.append((output[0] if isinstance(output, tuple) else output.last_hidden_state).size(0))

    hidden_state_backbone(model).register_forward_hook(record)
    return seen


def _assert_same_step(outputs, grads, expected, expected_grads):
    torch.testing.assert_close(outputs.loss, expected.loss, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(outputs.token_accuracy, expected.token_accuracy)
    assert outputs.logits is None
    assert grads and grads.keys() == expected_grads.keys()
    for name, grad in grads.items():
        torch.testing.assert_close(grad, expected_grads[name], rtol=1e-4, atol=1e-6, msg=name)


@pytest.mark.parametrize("loss_weight", [1.0, 0.3], ids=["unit-gradient", "rescaled-gradient"])
@pytest.mark.parametrize("given_count", [True, False], ids=["sum-over-count", "mean"])
@pytest.mark.parametrize("family", sorted(FAMILIES))
@pytest.mark.parametrize(
    ("rows", "tokens", "expected_rows"), [(8, 48, [2, 2, 2, 2]), (9, 48, [2, 2, 2, 2, 1])], ids=["even", "balanced"]
)
def test_micro_batches_of_whole_rows_sum_to_the_one_forwards_loss_and_gradients(
    family, given_count, loss_weight, rows, tokens, expected_rows, monkeypatch
):
    """Rows of 24 tokens under a bound of 48 tokens per forward: the backbone runs on 2+2+2+2 or 2+2+2+2+1 rows, and
    the loss, the token accuracy and every gradient equal the one forward's up to the order of the sums (the loss's
    denominator is the whole batch's; a loss gradient other than one rescales the summed gradients)."""
    monkeypatch.setattr(
        logprobs, "LOGIT_CHUNK_ELEMENTS", CHUNK_ROWS * _model(family).config.get_text_config().vocab_size
    )
    one_forward = _model(family)
    assert install_chunked_head_loss(one_forward, max_micro_batch_rows=None)
    ids, labels, supervised = _batch(one_forward, rows=rows)
    num_items = supervised if given_count else None
    expected, expected_grads = _loss_and_grads(one_forward, ids, labels, num_items, loss_weight)
    monkeypatch.setenv(chunked_head_loss.MICRO_BATCH_TOKENS_ENV, str(tokens))
    micro = _model(family)
    assert install_chunked_head_loss(micro, max_micro_batch_rows=None)
    seen = _backbone_rows(micro)
    outputs, grads = _loss_and_grads(micro, ids, labels, num_items, loss_weight)
    assert seen == expected_rows
    _assert_same_step(outputs, grads, expected, expected_grads)


def _backbone_varlen_lengths(model) -> list[int | None]:
    """Per backbone forward ``model`` runs from here on, the document length of the varlen set it was handed, else
    None."""
    seen = []

    def record(_module, _args, kwargs) -> None:
        cu_seq_lens = kwargs.get("cu_seq_lens_q")
        if cu_seq_lens is None:
            seen.append(None)
            return
        assert cu_seq_lens is kwargs["cu_seq_lens_k"] and cu_seq_lens.dtype == torch.int32
        assert kwargs["max_length_q"] == kwargs["max_length_k"] == int(cu_seq_lens[-1])
        assert cu_seq_lens.tolist() == [0, kwargs["max_length_q"]]
        seen.append(kwargs["max_length_q"])

    hidden_state_backbone(model).register_forward_pre_hook(record, with_kwargs=True)
    return seen


@pytest.mark.parametrize(
    ("tokens", "takes_the_set", "padded_row", "restarted_row", "expected"),
    [
        (24, True, None, None, [24] * 8),
        (24, True, 2, None, [24, 24, None, 24, 24, 24, 24, 24]),
        (24, True, None, 4, [24, 24, 24, 24, None, 24, 24, 24]),
        (48, True, None, None, [None] * 4),
        (24, False, None, None, [None] * 8),
    ],
    ids=["one-document-rows", "a-padded-row", "a-row-of-two-documents", "two-rows-a-micro-batch", "not-taken"],
)
def test_a_one_row_micro_batch_of_one_document_takes_its_varlen_set(
    tokens, takes_the_set, padded_row, restarted_row, expected, monkeypatch
):
    """Eight rows of 24 tokens: under a bound of 24 each runs alone and, where the model takes the set, a row of one
    document without padding is handed ``[0, 24]`` (the collator's set for a one-row batch); a padded row or one whose
    positions restart keeps transformers' own path, as does a micro-batch of two rows. The loss and every gradient stay
    the one forward's (the eager attention reads no varlen set)."""
    family = "muse_glimmer"
    monkeypatch.setattr(
        logprobs, "LOGIT_CHUNK_ELEMENTS", CHUNK_ROWS * _model(family).config.get_text_config().vocab_size
    )
    one_forward = _model(family)
    assert install_chunked_head_loss(one_forward, max_micro_batch_rows=None, one_document_varlen=takes_the_set)
    ids, labels, supervised = _batch(one_forward, rows=8)
    attention_mask = torch.ones_like(ids)
    position_ids = torch.arange(ids.size(1)).repeat(ids.size(0), 1)
    if padded_row is not None:
        attention_mask[padded_row, -1] = 0
        labels[padded_row, -1] = LABEL_IGNORE_INDEX
    if restarted_row is not None:
        position_ids[restarted_row, 12:] = torch.arange(ids.size(1) - 12)
    supervised = (labels[:, 1:] != LABEL_IGNORE_INDEX).sum()
    rows = {"attention_mask": attention_mask, "position_ids": position_ids}

    def step(model):
        model.zero_grad(set_to_none=True)
        outputs = model(input_ids=ids, labels=labels, use_cache=False, num_items_in_batch=supervised, **rows)
        outputs.loss.backward()
        return outputs, {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}

    expected_step = step(one_forward)
    monkeypatch.setenv(chunked_head_loss.MICRO_BATCH_TOKENS_ENV, str(tokens))
    micro = _model(family)
    assert install_chunked_head_loss(micro, max_micro_batch_rows=None, one_document_varlen=takes_the_set)
    seen = _backbone_varlen_lengths(micro)
    _assert_same_step(*step(micro), *expected_step)
    assert seen == expected


@pytest.mark.parametrize(
    ("rows", "tokens", "expected_rows"),
    [
        (6, 0, [6]),
        (6, 6 * 24, [6]),
        (6, 36, [1] * 6),
        (6, 37, [6]),
        (6, 23, [6]),
        (8, 48, [2] * 4),
        (8, 49, [8]),
        (9, 48, [2, 2, 2, 2, 1]),
    ],
    ids=[
        "unset",
        "the-whole-batch",
        "four-bounds-exactly",
        "a-token-under-four-bounds",
        "a-row-over-the-bound",
        "two-rows-four-bounds",
        "two-rows-a-token-under",
        "balanced",
    ],
)
def test_the_micro_batch_is_a_rule_on_tokens_per_forward(rows, tokens, expected_rows, monkeypatch):
    """At most tokens // length rows per forward, in the fewest micro-batches, as equal as whole rows allow; one
    forward when the batch holds fewer than four bounds' tokens or one row is over the bound (both sides of each)."""
    monkeypatch.setenv(chunked_head_loss.MICRO_BATCH_TOKENS_ENV, str(tokens))
    model = _installed("muse_glimmer", monkeypatch)
    seen = _backbone_rows(model)
    ids, labels, supervised = _batch(model, rows=rows)
    _loss_and_grads(model, ids, labels, supervised)
    assert seen == expected_rows


@pytest.mark.parametrize("raw", [None, "0", "48"], ids=["unset", "zero", "explicit"])
def test_an_unset_bound_is_the_plans_and_splits_with_no_fewest_count_of_bounds(raw, monkeypatch):
    """Under HALO_SFT_PLANNED_MICRO_BATCH=1, an unset bound takes the bound the checkpointing plan sets: 3 rows of 24
    under 48 tokens run as 2 + 1 rows (under the variable's rule, fewer than four bounds' tokens keep one forward),
    with the one forward's loss and gradients. ``0`` or a value of the variable, or switch off, leave the plan no bound
    to set."""
    monkeypatch.setenv(chunked_head_loss.PLANNED_MICRO_BATCH_ENV, "1")
    if raw is None:
        monkeypatch.delenv(chunked_head_loss.MICRO_BATCH_TOKENS_ENV, raising=False)
    else:
        monkeypatch.setenv(chunked_head_loss.MICRO_BATCH_TOKENS_ENV, raw)
    model = _installed("qwen3", monkeypatch)
    planned = chunked_head_loss.find_planned_micro_batch_model(model)
    seen = _backbone_rows(model)
    ids, labels, supervised = _batch(model, rows=3)
    expected, expected_grads = _loss_and_grads(model, ids, labels, supervised)
    assert seen == [3]
    if raw is not None:
        assert planned is None
        return
    assert planned is model
    chunked_head_loss.apply_planned_micro_batch_tokens(model, 48)
    outputs, grads = _loss_and_grads(model, ids, labels, supervised)
    assert seen == [3, 2, 1]
    _assert_same_step(outputs, grads, expected, expected_grads)


def test_a_call_the_micro_batches_cannot_split_runs_as_one_forward(monkeypatch):
    """No gradient (an evaluation under no_grad), another tensor argument, or an output the micro-batches do not
    assemble: one forward of the whole batch."""
    monkeypatch.setenv(chunked_head_loss.MICRO_BATCH_TOKENS_ENV, "24")
    model = _installed("muse_glimmer", monkeypatch)
    seen = _backbone_rows(model)
    ids, labels, supervised = _batch(model, rows=4)
    with torch.no_grad():
        model(input_ids=ids, labels=labels, use_cache=False)
    assert seen == [4]
    seen.clear()
    model(input_ids=ids, labels=labels, use_cache=False, output_hidden_states=True)
    assert seen == [4]
    seen.clear()
    model(input_ids=ids, labels=labels, use_cache=False, cache_position=torch.arange(ids.size(1)))
    assert seen == [4]
    seen.clear()
    model(input_ids=ids, labels=labels, use_cache=False, attention_mask=torch.ones_like(ids))
    assert seen == [1, 1, 1, 1]


def _lora_model(*, checkpointing: bool, dropout: float):
    """The row's shape: LoRA adapters (the only trainable parameters) over a frozen base, the chunked loss installed
    before the adapters wrap the model as the SFT script installs it, every lora_B non-zero."""
    base = glimmer()
    base.requires_grad_(False)
    assert install_chunked_head_loss(base, max_micro_batch_rows=None)
    model = adapted(base, lora_dropout=dropout)
    generator = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_B" in name:
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.05)
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return base, model.train()


def _seeded_step(model, ids, labels, num_items):
    """One training step from the same RNG state, and the CPU generator's state after it."""
    model.zero_grad(set_to_none=True)
    torch.manual_seed(4)
    outputs = model(input_ids=ids, labels=labels, use_cache=False, num_items_in_batch=num_items)
    outputs.loss.backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    return outputs, grads, torch.get_rng_state()


@pytest.mark.parametrize("dropout", [0.0, 0.05], ids=["no-dropout", "row-dropout"])
@pytest.mark.parametrize("checkpointing", [False, True], ids=["eager", "checkpointed"])
def test_a_lora_runs_micro_batches_are_its_one_forward_with_the_same_dropout_masks(
    checkpointing, dropout, monkeypatch
):
    """The micro-batches' adapter gradients equal the one forward's up to the order of the sums, under non-reentrant
    checkpointing too. With the row's dropout of 0.05 that holds only because every micro-batch, and every checkpointed
    replay, applies the one forward's masks; and the step leaves the generator where the one forward leaves it."""
    monkeypatch.setattr(logprobs, "LOGIT_CHUNK_ELEMENTS", CHUNK_ROWS * glimmer().config.get_text_config().vocab_size)
    _, one_forward = _lora_model(checkpointing=checkpointing, dropout=dropout)
    ids, labels, supervised = _batch(one_forward, rows=4)
    expected, expected_grads, expected_rng = _seeded_step(one_forward, ids, labels, supervised)
    monkeypatch.setenv(chunked_head_loss.MICRO_BATCH_TOKENS_ENV, str(24))
    base, micro = _lora_model(checkpointing=checkpointing, dropout=dropout)
    seen = _backbone_rows(base)
    outputs, grads, rng = _seeded_step(micro, ids, labels, supervised)
    assert seen == [1, 1, 1, 1]
    assert all("lora_" in name for name in grads) and len(grads) == len(expected_grads) > 0
    _assert_same_step(outputs, grads, expected, expected_grads)
    assert torch.equal(rng, expected_rng)
    dropouts = [module for module in micro.modules() if isinstance(module, torch.nn.Dropout)]
    assert all("forward" not in vars(module) for module in dropouts)  # each dropout's own forward again


def test_micro_batches_drawing_their_own_dropout_masks_fail_the_parity(monkeypatch):
    """The negative control: each micro-batch drawing its own masks (plain dropout) gives other gradients."""
    monkeypatch.setattr(logprobs, "LOGIT_CHUNK_ELEMENTS", CHUNK_ROWS * glimmer().config.get_text_config().vocab_size)
    _, one_forward = _lora_model(checkpointing=False, dropout=0.05)
    ids, labels, supervised = _batch(one_forward, rows=4)
    _, expected_grads, _ = _seeded_step(one_forward, ids, labels, supervised)
    monkeypatch.setenv(chunked_head_loss.MICRO_BATCH_TOKENS_ENV, str(24))
    monkeypatch.setattr(
        micro_batch_dropout.StockDropoutStream,
        "_dropout",
        lambda _self, module, x: torch.nn.functional.dropout(x, module.p, module.training),
    )
    _, micro = _lora_model(checkpointing=False, dropout=0.05)
    _, grads, _ = _seeded_step(micro, ids, labels, supervised)
    assert any(not torch.allclose(grads[name], expected_grads[name], rtol=1e-4, atol=1e-6) for name in grads)


def test_a_step_whose_dropout_the_stream_cannot_keep_runs_as_one_forward(monkeypatch):
    """Attention dropout in the config, or an active dropout module that is not a LoRA adapter's: one forward."""
    monkeypatch.setattr(logprobs, "LOGIT_CHUNK_ELEMENTS", CHUNK_ROWS * glimmer().config.get_text_config().vocab_size)
    monkeypatch.setenv(chunked_head_loss.MICRO_BATCH_TOKENS_ENV, str(24))
    base, model = _lora_model(checkpointing=False, dropout=0.05)
    seen = _backbone_rows(base)
    ids, labels, supervised = _batch(model, rows=4)
    text = base.config.get_text_config()
    text.attention_dropout = 0.1
    _seeded_step(model, ids, labels, supervised)
    assert seen == [4]
    text.attention_dropout = 0.0
    base.extra_dropout = torch.nn.Dropout(0.1)
    _seeded_step(model, ids, labels, supervised)
    assert seen == [4, 4]
    del base.extra_dropout
    _seeded_step(model, ids, labels, supervised)
    assert seen == [4, 4, 1, 1, 1, 1]


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [(None, 6 * 24), (0, 6 * 24), (6 * 24, 6 * 24), (36, 24), (37, 6 * 24), (24, 24), (23, 6 * 24)],
    ids=[
        "unset",
        "zero",
        "the-whole-batch",
        "four-bounds-exactly",
        "a-token-under-four-bounds",
        "one-row",
        "over-a-row",
    ],
)
def test_the_plan_prices_the_tokens_one_forward_holds(tokens, expected, monkeypatch):
    """The checkpointing plan's bound on a micro-batch's tokens is one forward's under the same rule as the
    forward's: whole rows of the run's length, the batch's when the rule keeps one forward."""
    if tokens is None:
        monkeypatch.delenv(chunked_head_loss.MICRO_BATCH_TOKENS_ENV, raising=False)
    else:
        monkeypatch.setenv(chunked_head_loss.MICRO_BATCH_TOKENS_ENV, str(tokens))
    assert chunked_head_loss.micro_batch_forward_tokens(6 * 24, 6, 24) == expected
    assert chunked_head_loss.micro_batch_forward_tokens(None, 6, 24) is None
    assert chunked_head_loss.micro_batch_forward_tokens(6 * 24, 6, None) == 6 * 24


def test_a_micro_batched_step_freezes_the_collector_on_cuda_only_and_the_switch_turns_it_off(monkeypatch):
    assert chunked_head_loss.freezes_collector(torch.device("cuda", 0))
    assert not chunked_head_loss.freezes_collector(torch.device("cpu"))
    monkeypatch.setattr(chunked_head_loss, "GC_FREEZE", False)
    assert not chunked_head_loss.freezes_collector(torch.device("cuda", 0))


def test_the_collector_is_frozen_once_per_process_after_a_collection(monkeypatch):
    calls = []
    monkeypatch.setattr(chunked_head_loss.gc, "collect", lambda: calls.append("collect"))
    monkeypatch.setattr(chunked_head_loss.gc, "freeze", lambda: calls.append("freeze"))
    chunked_head_loss._freeze_long_lived_objects.cache_clear()
    try:
        chunked_head_loss._freeze_long_lived_objects()
        chunked_head_loss._freeze_long_lived_objects()
    finally:
        chunked_head_loss._freeze_long_lived_objects.cache_clear()
    assert calls == ["collect", "freeze"]


def test_a_micro_batched_step_on_the_cpu_leaves_the_collector_as_it_is(monkeypatch):
    monkeypatch.setenv(chunked_head_loss.MICRO_BATCH_TOKENS_ENV, "24")
    model = _installed("muse_glimmer", monkeypatch)
    ids, labels, _ = _batch(model, rows=4)
    monkeypatch.setattr(chunked_head_loss.gc, "freeze", lambda: pytest.fail("froze the collector on the CPU"))
    model(input_ids=ids, labels=labels, use_cache=False).loss.backward()


def test_the_backbone_is_looked_up_once_per_model_and_read_along_its_path(monkeypatch):
    """Two micro-batched steps look the backbone up once. A module of the same type put at its path is read from
    there without a new lookup; a module of another type there (a wrapper) is looked up again."""
    monkeypatch.setenv(chunked_head_loss.MICRO_BATCH_TOKENS_ENV, "24")
    model = _installed("muse_glimmer", monkeypatch)
    lookups = []
    real = chunked_head_loss.hidden_state_backbone
    monkeypatch.setattr(chunked_head_loss, "hidden_state_backbone", lambda m: lookups.append(m) or real(m))
    ids, labels, _ = _batch(model, rows=4)
    for _ in range(2):
        model(input_ids=ids, labels=labels, use_cache=False).loss.backward()
    assert len(lookups) == 1
    backbone = chunked_head_loss._backbone(model)
    parent_path, _, name = chunked_head_loss.find_module_path(model, backbone).rpartition(".")
    parent = model.get_submodule(parent_path)
    replacement = copy.deepcopy(backbone)
    setattr(parent, name, replacement)
    assert chunked_head_loss._backbone(model) is replacement and len(lookups) == 1
    replacement.__class__ = type("Wrapped", (type(replacement),), {})
    assert chunked_head_loss._backbone(model) is replacement and len(lookups) == 2


def test_fused_chunk_rows_bounds_memory_and_aligns_to_128():
    assert fused_chunked_ce.resolve_fused_chunk_rows(151936, 2) == 2048
    assert fused_chunked_ce.resolve_fused_chunk_rows(262144, 2) == 1152
    assert fused_chunked_ce.resolve_fused_chunk_rows(201088, 2) == 1536
    for vocab in (128, 32000, 151936, 201088, 262144):
        rows = fused_chunked_ce.resolve_fused_chunk_rows(vocab, 2)
        assert rows >= 1 and rows * vocab * 2 <= fused_chunked_ce.MAX_LOGIT_CHUNK_BYTES
        if rows >= 128:
            assert rows % 128 == 0


def test_fused_switch_removes_chunk_floor_and_skips_backbone_head_row(monkeypatch):
    """Under HALO_FUSED_CHUNKED_HEAD_LOSS=1 the MIN_LOGIT_CHUNKS floor is dropped, logits_to_keep=slice(0, 0)
    avoids the wasted backbone head row, and loss, gradients and token accuracy match the model's own forward on both
    qwen3 and muse_glimmer; off, the floor and 1-row backbone call stay unchanged."""
    for family in sorted(FAMILIES):
        reference = _model(family)
        ids, labels, supervised = _batch(reference)
        expected, expected_grads = _loss_and_grads(reference, ids, labels, supervised, loss_weight=0.3)

        # Default (switch off): floor refuses a tiny micro-batch bound.
        monkeypatch.delenv(chunked_head_loss.FUSED_CHUNKED_HEAD_LOSS_ENV, raising=False)
        off_model = _model(family)
        assert not install_chunked_head_loss(off_model, max_micro_batch_rows=1)

        # Switch on: installs at max_micro_batch_rows=1 and projects zero rows in the backbone call.
        monkeypatch.setenv(chunked_head_loss.FUSED_CHUNKED_HEAD_LOSS_ENV, "1")
        on_model = _model(family)
        assert install_chunked_head_loss(on_model, max_micro_batch_rows=1)
        head_rows = []
        on_model.get_output_embeddings().register_forward_hook(
            lambda _m, inp, _out, acc=head_rows: acc.append(inp[0].shape[:-1].numel())
        )
        outputs, grads = _loss_and_grads(on_model, ids, labels, supervised, loss_weight=0.3)
        assert head_rows[0] == 0 and sum(head_rows) == supervised
        torch.testing.assert_close(outputs.loss, expected.loss, rtol=1e-5, atol=1e-6)
        assert outputs.logits is None
        targets = labels[:, 1:]
        hits = (expected.logits[:, :-1].argmax(dim=-1) == targets) & (targets != LABEL_IGNORE_INDEX)
        torch.testing.assert_close(outputs.token_accuracy, hits.sum() / supervised)
        assert grads and grads.keys() == expected_grads.keys()
        for name, grad in grads.items():
            torch.testing.assert_close(grad, expected_grads[name], rtol=1e-4, atol=1e-6, msg=name)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
