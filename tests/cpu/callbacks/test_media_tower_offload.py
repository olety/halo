#!/usr/bin/env python
"""``MediaTowerOffloadCallback``: a text run's frozen towers leave the training device at train begin, a text batch
then trains to the bit as with them in place, and training's end brings them back; a tower that trains, or one already
on the offload device, stays where it is."""

import pytest
import torch

from halo.callbacks.media_tower_offload import MediaTowerOffloadCallback
from tests.common.fused_lora_block_models import adapted, batch, glimmer

# The meta device as the offload device: a text forward that read a tower would fail or turn meta.
META = torch.device("meta")


def _loss_and_grads(model, ids, labels):
    torch.manual_seed(5)  # the same LoRA dropout draws
    loss = model(input_ids=ids, labels=labels, use_cache=False).loss
    loss.backward()
    return loss, {name: p.grad for name, p in model.named_parameters() if p.grad is not None}


def test_a_text_run_trains_with_its_frozen_towers_off_the_device(monkeypatch):
    """Built on the model before the adapters wrap it, as the SFT script does; the towers move at train begin."""
    base = glimmer()
    callback = MediaTowerOffloadCallback(base, offload_device=META)
    model, reference = adapted(base).train(), adapted(glimmer()).train()
    assert callback.names == ["model.vision_tower", "model.vision_adapter", "model.vision_projection"]
    callback.on_train_begin(None, None, None)
    towers = [p for tower in callback.towers for p in tower.parameters()]
    assert all(p.is_meta for p in towers) and sum(p.is_meta for p in model.parameters()) == len(towers)
    ids, labels = batch(model)
    loss, grads = _loss_and_grads(model, ids, labels)
    expected, expected_grads = _loss_and_grads(reference, ids, labels)
    assert torch.equal(loss, expected) and grads.keys() == expected_grads.keys()
    assert all(torch.equal(grads[name], expected_grads[name]) for name in grads)
    moves = []
    monkeypatch.setattr(torch.nn.Module, "to", lambda module, device: moves.append((module, device)))
    callback.on_train_end(None, None, None)
    assert moves == [(tower, torch.device("cpu")) for tower in callback.towers] and callback.device is None


@pytest.mark.parametrize("case", ["the towers train", "the towers wait on the offload device"])
def test_a_tower_that_trains_or_already_waits_stays_where_it_is(case):
    model = glimmer()  # a full fine-tune: every tower parameter trains
    offload_device = META
    if case != "the towers train":
        model.requires_grad_(False)
        offload_device = torch.device("cpu")
    callback = MediaTowerOffloadCallback(model, offload_device=offload_device)
    callback.on_train_begin(None, None, None)
    callback.on_train_end(None, None, None)
    assert callback.device is None and not any(p.is_meta for p in model.parameters())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
