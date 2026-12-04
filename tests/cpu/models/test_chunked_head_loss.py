"""``install_chunked_head_loss``: a labelled training forward scores its loss over the head's logits of the supervised
rows in row chunks, equal to the model's own loss, gradients and token accuracy, projects each supervised row once and
no other, and never more rows than a chunk, and reads nothing back to the host after the backbone's forward; every
other call is the model's own, and a model outside the audited plain-loss types keeps its forward."""

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from halo.kernels import logprobs
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, cross_entropy_sum
from halo.models import chunked_head_loss
from halo.models.chunked_head_loss import install_chunked_head_loss
from halo.models.head_transform import resolve_head_transform
from halo.models.introspection.module_tree import hidden_state_backbone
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
