"""A single-GPU text run's frozen media towers (a composite's vision or audio encoder and its projector) wait on the
CPU while it trains: no text batch reaches them, and the GPU memory they held goes to the activations the
checkpointing plan sizes (Muse Glimmer 30B's vision tower, adapter and projection: 3.6 GiB). Training's end brings
them back, before the run's final save and anything else that reads them."""

import logging

import torch
import torch.nn as nn
from transformers import TrainerCallback

from halo.models.introspection.module_tree import media_module_names

logger = logging.getLogger(__name__)
HOST = torch.device("cpu")


class MediaTowerOffloadCallback(TrainerCallback):
    """At train begin, after the trainer placed the model and the adapters froze the base, moves the towers to
    ``offload_device`` if every tower parameter is frozen and on another device; else changes nothing. Install it
    only on a single-process run whose batches never hold media."""

    def __init__(self, model: nn.Module, offload_device: torch.device = HOST):
        self.names = media_module_names(model)
        self.towers = [model.get_submodule(name) for name in self.names]
        self.offload_device, self.device = offload_device, None

    def on_train_begin(self, args, state, control, **kwargs):
        parameters = [p for tower in self.towers for p in tower.parameters()]
        if not parameters or any(p.requires_grad or p.device == self.offload_device for p in parameters):
            return
        self.device = parameters[0].device
        for tower in self.towers:
            tower.to(self.offload_device)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        size = sum(p.numel() * p.element_size() for p in parameters) / 2**30
        logger.info(
            "Frozen media towers %s wait on %s while training: %.2f GiB.", self.names, self.offload_device, size
        )

    def on_train_end(self, args, state, control, **kwargs):
        if self.device is not None:
            for tower in self.towers:
                tower.to(self.device)
            self.device = None
