"""The one forward's dropout stream in a step run as micro-batches of whole rows
(:mod:`halo.models.chunked_head_loss`): each LoRA dropout module draws, for a micro-batch's rows, exactly the mask the
step's one forward would draw for those rows, and the step leaves the generator where the one forward leaves it."""

from __future__ import annotations

import functools

import torch
import torch.nn as nn

from halo.kernels.stock_dropout import DropoutRows, philox_increment, replica_matches_device


def stream_of(module: nn.Module) -> StockDropoutStream | None:
    """The stream whose patch is ``module``'s forward now, or None."""
    bound = vars(module).get("forward")
    owner = getattr(getattr(bound, "func", None), "__self__", None)
    return owner if isinstance(owner, StockDropoutStream) and bound.args[:1] == (module,) else None


def _active(module: nn.Module) -> bool:
    return isinstance(module, nn.Dropout) and module.training and module.p > 0


class StockDropoutStream:
    _halo_dropout_stream = True
    """Patches each LoRA dropout module's forward on entry and restores it on exit; :meth:`micro_batch` names the rows
    the calls in between belong to.

    On CUDA the module's first call in the step takes the generator's ``(seed, offset)`` and advances it as
    ``native_dropout`` of the whole batch's input would; every call for any micro-batch, and every checkpointed replay,
    then draws its rows from that state with :func:`halo.kernels.stock_dropout.dropout_rows`, so no mask outlives its
    micro-batch. The replica is checked against ``native_dropout`` on the device first; where it differs, the step runs
    as one forward. On the CPU, where dropout is ``input * empty_like(input).bernoulli_(1 - p) / (1 - p)``, the first
    call draws the whole batch's noise and later calls take their rows of it."""

    def __init__(self, modules: list[nn.Dropout], batch_rows: int):
        self._modules = modules
        self._batch_rows = batch_rows
        self._rows = (0, batch_rows)
        self._records: dict[nn.Module, object] = {}

    @classmethod
    def for_model(cls, model: nn.Module, batch_rows: int) -> StockDropoutStream | None:
        """The stream for one micro-batched step of ``model``, or None when it cannot keep the one forward's stream:
        an active dropout that is not a plain LoRA ``nn.Dropout``, attention dropout in the config, a module already
        patched, or a CUDA device where the replica does not match ``native_dropout``."""
        text = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
        if getattr(text, "attention_dropout", 0.0):
            return None
        lora = {
            id(dropout)
            for module in model.modules()
            if isinstance(getattr(module, "lora_dropout", None), nn.ModuleDict)
            for dropout in module.lora_dropout.values()
        }
        modules = []
        for module in model.modules():
            if not _active(module):
                continue
            if id(module) not in lora or type(module) is not nn.Dropout or module.inplace or module.p >= 1:
                return None
            if "forward" in vars(module):
                return None
            modules.append(module)
        device = model.get_output_embeddings().weight.device
        if modules and device.type == "cuda" and not replica_matches_device(device.index):
            return None
        return cls(modules, batch_rows)

    def __enter__(self) -> StockDropoutStream:
        for module in self._modules:
            module.forward = functools.partial(self._dropout, module)
        return self

    def __exit__(self, *_exc) -> None:
        for module in self._modules:
            vars(module).pop("forward", None)
        self._records.clear()

    def micro_batch(self, start: int, stop: int) -> None:
        """The calls from here on draw the rows ``[start, stop)`` of the batch."""
        self._rows = (start, stop)

    def _span(self, x: torch.Tensor) -> tuple[int, int]:
        start, stop = self._rows
        per_row, remainder = divmod(x.numel(), stop - start)
        if remainder:
            raise RuntimeError(f"a LoRA dropout input of {x.numel()} elements does not split into {stop - start} rows")
        return per_row * self._batch_rows, per_row * start

    def draw(self, module: nn.Dropout, x: torch.Tensor) -> tuple[int, int, int, int]:
        """``(numel, first, seed, offset)`` of a CUDA input of the current rows, as :func:`dropout_rows` takes them:
        the module's first call in the step takes the generator's state and advances it as the one forward would."""
        numel, first = self._span(x)
        record = self._records.get(module)
        if record is None:
            generator = torch.cuda.default_generators[x.device.index]
            record = (generator.initial_seed(), generator.get_offset())
            generator.set_offset(record[1] + philox_increment(numel, x.device))
            self._records[module] = record
        return numel, first, *record

    def _dropout(self, module: nn.Dropout, x: torch.Tensor) -> torch.Tensor:
        if not module.training or x.numel() == 0:
            return x
        if x.is_cuda:
            return DropoutRows.apply(x, module.p, *self.draw(module, x))
        numel, first = self._span(x)
        record = self._records.get(module)
        if record is None:
            record = x.new_empty(numel).bernoulli_(1 - module.p).div_(1 - module.p)
            self._records[module] = record
        return x * record[first : first + x.numel()].view_as(x)
