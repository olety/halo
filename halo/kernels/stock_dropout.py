"""Rows of a tensor's dropout, bit for bit the mask and output torch's CUDA ``native_dropout`` draws for the whole
tensor from the same generator state, without drawing the rest of the tensor: :func:`dropout_rows` computes them and
:func:`replica_matches_device` checks them against ``native_dropout`` on the device before a run relies on them."""

from __future__ import annotations

import functools
import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

BLOCK_THREADS = 256
# Words per curand draw, and the draws one unvectorized iteration consumes per thread.
WORDS_PER_DRAW = 4
# Bytes one vectorized load of the dropout kernel reads.
VECTOR_BYTES = 16
# 2^-32 and 2^-33: curand's word-to-uniform map.
_UNIFORM_SCALE = 2.3283064365386963e-10
_UNIFORM_SHIFT = 1.1641532182693481e-10
_TILE_ROWS = 256
_ELEMENT_BLOCK = 1024


def is_non_overlapping_and_dense(tensor: torch.Tensor) -> bool:
    """ATen's ``is_non_overlapping_and_dense``: the elements fill their span of memory once each, in some order of
    the dimensions (dimensions of size 0 or 1 ignored)."""
    sizes, strides = tensor.shape, tensor.stride()
    if tensor.dim() == 1:
        return sizes[0] < 2 or strides[0] == 1
    order = sorted((d for d in range(tensor.dim()) if sizes[d] >= 2), key=lambda d: strides[d])
    required = 1
    for d in order:
        if strides[d] != required:
            return False
        required *= sizes[d]
    return True


def launch_threads(numel: int, device: torch.device) -> int:
    """The threads of the dropout kernel's grid for a ``numel``-element tensor on ``device``."""
    return _launch_threads(numel, device.index if device.index is not None else torch.cuda.current_device())


@functools.cache
def _launch_threads(numel: int, device_index: int) -> int:
    """:func:`launch_threads` by device index, once per size: a step calls it for every LoRA dropout."""
    props = torch.cuda.get_device_properties(device_index)
    blocks_per_sm = props.max_threads_per_multi_processor // BLOCK_THREADS
    blocks = min(props.multi_processor_count * blocks_per_sm, (numel + BLOCK_THREADS - 1) // BLOCK_THREADS)
    return BLOCK_THREADS * blocks


def philox_increment(numel: int, device: torch.device) -> int:
    """How far one ``native_dropout`` of a ``numel``-element tensor on ``device`` advances the generator's offset."""
    per_thread = ((numel - 1) // (launch_threads(numel, device) * WORDS_PER_DRAW) + 1) * WORDS_PER_DRAW
    return (per_thread + 3) // 4 * 4


def vector_width(rows: torch.Tensor, numel: int) -> int:
    """The elements one thread loads at once for a ``numel``-element tensor laid out and aligned as ``rows``: the
    dropout kernel's choice from the data pointer's alignment, capped at 16 bytes, halved until it divides ``numel``
    (its output and mask are allocated like the input, so they divide alike)."""
    if not (rows.is_contiguous() or is_non_overlapping_and_dense(rows)):
        return 1
    size, address = rows.element_size(), rows.data_ptr()
    width = next((w for w in (8, 4, 2) if address % (w * size) == 0), 1)
    width = min(width, VECTOR_BYTES // size)
    while width > 1 and numel % width:
        width //= 2
    return width


@triton.jit
def _philox_words(seed, draw, thread):
    """The four words of curand Philox4x32-10 draw ``draw`` (int64) of subsequence ``thread`` (int64) under ``seed``."""
    c0 = (draw & 0xFFFFFFFF).to(tl.uint32)
    c1 = (draw >> 32).to(tl.uint32)
    c2 = (thread & 0xFFFFFFFF).to(tl.uint32)
    c3 = (thread >> 32).to(tl.uint32)
    return tl.philox(seed, c0, c1, c2, c3, 10)


@triton.jit
def _keep_and_store(x_ptr, out_ptr, mask_ptr, offsets, valid, word, keep, scale):
    uniform = word.to(tl.float32) * 2.3283064365386963e-10 + 1.1641532182693481e-10
    kept = uniform < keep
    x = tl.load(x_ptr + offsets, mask=valid, other=0.0)
    y = x.to(tl.float32) * kept.to(tl.float32) * scale
    tl.store(out_ptr + offsets, y.to(out_ptr.dtype.element_ty), mask=valid)
    tl.store(mask_ptr + offsets, kept, mask=valid)


@triton.jit(do_not_specialize=["first", "seed", "philox_draw"])
def _dropout_tile_kernel(
    x_ptr,
    out_ptr,
    mask_ptr,
    n,
    first,
    seed,
    philox_draw,
    threads,
    keep,
    scale,
    VEC: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Vectorized layouts, ``first`` a multiple of ``VEC``: one tile row per vector the dropout kernel loads (``VEC``
    consecutive elements, so the loads and stores are as wide as its), from one Philox draw (two at ``VEC`` 8)."""
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS).to(tl.int64)
    vector = first // VEC + row
    thread = vector % threads
    iteration = vector // threads
    column = tl.arange(0, VEC)[None, :]
    if VEC == 8:
        a0, a1, a2, a3 = _philox_words(seed, philox_draw + 2 * iteration, thread)
        b0, b1, b2, b3 = _philox_words(seed, philox_draw + 2 * iteration + 1, thread)
        word = tl.where(
            column == 0,
            a0[:, None],
            tl.where(
                column == 1,
                a1[:, None],
                tl.where(
                    column == 2,
                    a2[:, None],
                    tl.where(
                        column == 3,
                        a3[:, None],
                        tl.where(
                            column == 4,
                            b0[:, None],
                            tl.where(column == 5, b1[:, None], tl.where(column == 6, b2[:, None], b3[:, None])),
                        ),
                    ),
                ),
            ),
        )
    else:
        w0, w1, w2, w3 = _philox_words(seed, philox_draw + iteration, thread)
        word = tl.where(
            column == 0,
            w0[:, None],
            tl.where(column == 1, w1[:, None], tl.where(column == 2, w2[:, None], w3[:, None])),
        )
    offsets = row[:, None] * VEC + column
    _keep_and_store(x_ptr, out_ptr, mask_ptr, offsets, offsets < n, word, keep, scale)


@triton.jit(do_not_specialize=["n", "first", "seed", "philox_draw"])
def _dropout_element_kernel(
    x_ptr,
    out_ptr,
    mask_ptr,
    n,
    first,
    seed,
    philox_draw,
    threads,
    keep,
    scale,
    VEC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Any layout and any ``first``: one Philox draw per element, its word picked by the element's place."""
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    element = first + offsets
    if VEC == 1:
        thread = element % threads
        place = element // threads
        draw = place // 4
        lane = place % 4
    else:
        group = element // VEC
        thread = group % threads
        iteration = group // threads
        if VEC == 8:
            draw = 2 * iteration + (element % VEC) // 4
            lane = element % 4
        else:
            draw = iteration
            lane = element % VEC
    w0, w1, w2, w3 = _philox_words(seed, philox_draw + draw, thread)
    word = tl.where(lane == 0, w0, tl.where(lane == 1, w1, tl.where(lane == 2, w2, w3)))
    _keep_and_store(x_ptr, out_ptr, mask_ptr, offsets, offsets < n, word, keep, scale)


@functools.cache
def keep_probability(p: float) -> float:
    """``float(1 - p)``, the kernel's keep threshold, as a Python float."""
    return torch.tensor(1.0 - p, dtype=torch.float32).item()


@functools.cache
def keep_scale(p: float) -> float:
    """``float(1 / float(1 - p))``, the scale of a kept element, as a Python float."""
    return torch.tensor(1.0 / keep_probability(p), dtype=torch.float32).item()


def dropout_rows(
    rows: torch.Tensor, p: float, *, numel: int, first: int, seed: int, offset: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(output, mask)`` of the elements ``[first, first + rows.numel())`` of an ``numel``-element tensor laid out and
    aligned as ``rows`` (a dense layout is read in memory order, which for the row-major tensors dropout meets is the
    logical one; any other in logical order), as ``native_dropout(tensor, p, True)`` draws them at generator state
    ``(seed, offset)``.

    Torch 2.11's fused dropout kernel (aten/src/ATen/native/cuda/Dropout.cu) launches 256-thread blocks, ``min(SMs x
    maxThreadsPerSM / 256, ceil(n / 256))`` of them for an ``n``-element tensor, and takes ``(offset, increment)`` from
    the generator with increment ``((n - 1) // (threads x 4) + 1) x 4``. Thread ``t`` seeds curand's Philox4x32-10 with
    the generator's seed, subsequence ``t`` and that offset, so its ``c``-th draw of four 32-bit words is the Philox
    block of counter ``(offset / 4 + c, t)``. A dense tensor aligned for ``VEC`` elements (``VEC`` = 16 bytes' worth,
    halved until it divides ``n``) gives thread ``t`` the elements ``VEC x (t + i x threads)`` onward in iteration
    ``i``: two draws per iteration at ``VEC`` 8, one at 4, and one at 2 of which the first two words are used. Any
    other tensor takes the unvectorized kernel: element ``t + threads x (4 i + w)`` takes word ``w`` of draw ``i``. A
    word ``u`` keeps its element when ``u x 2^-32 + 2^-33 < float(1 - p)``, and the output is ``x x keep x float(1 /
    float(1 - p))`` in fp32, rounded to the tensor's dtype."""
    keep, scale = keep_probability(p), keep_scale(p)
    threads = launch_threads(numel, rows.device)
    width = vector_width(rows, numel)
    if width > 1 and not rows.is_contiguous():
        raise ValueError("dropout_rows reads a dense tensor in memory order; this one is dense but not row-major")
    source = rows.contiguous()
    output = torch.empty_like(source)
    mask = torch.empty_like(source, dtype=torch.bool)
    n = source.numel()
    seed = seed - (1 << 64) if seed >= 1 << 63 else seed
    draw = offset // 4
    if width > 1 and first % width == 0:
        grid = (triton.cdiv(triton.cdiv(n, width), _TILE_ROWS),)
        _dropout_tile_kernel[grid](
            source, output, mask, n, first, seed, draw, threads, keep, scale, VEC=width, ROWS=_TILE_ROWS
        )
    else:
        grid = (triton.cdiv(n, _ELEMENT_BLOCK),)
        _dropout_element_kernel[grid](
            source, output, mask, n, first, seed, draw, threads, keep, scale, VEC=width, BLOCK=_ELEMENT_BLOCK
        )
    return output, mask


class DropoutRows(torch.autograd.Function):
    """:func:`dropout_rows`'s output with ``native_dropout``'s backward: the gradient times the mask times
    ``1 / (1 - p)``, by the same kernel."""

    @staticmethod
    def forward(ctx, rows, p, numel, first, seed, offset):
        output, mask = dropout_rows(rows, p, numel=numel, first=first, seed=seed, offset=offset)
        ctx.save_for_backward(mask)
        ctx.scale = 1.0 / (1.0 - p)
        return output

    @staticmethod
    def backward(ctx, grad):
        (mask,) = ctx.saved_tensors
        return torch.ops.aten.native_dropout_backward(grad, mask, ctx.scale), None, None, None, None, None


# Tensors the probe draws whole and in rows: every layout branch (vector widths 8, 4, 2 and 1, a misaligned start, a
# strided view), a grid under the device's cap and several iterations at it. (elements, start in elements, stride).
_PROBE_LAYOUTS = (
    (4_000, 0, 1),
    (3 * 8 * 1056 * 256 + 4_096, 0, 1),
    (2 * 4 * 1056 * 256 + 4_100, 0, 1),
    (1056 * 256 * 4 + 2_002, 0, 1),
    (1056 * 256 * 4 + 1_001, 0, 1),
    (1056 * 256 * 3 + 40_000, 3, 1),
    (1056 * 256 * 2 + 30_000, 0, 2),
)
_PROBE_PROBABILITIES = (0.05, 0.5)


def _probe_layout(device, dtype, numel, start, stride, p) -> str | None:
    total = start + numel * stride
    buffer = torch.randn(total, device=device, dtype=torch.float32).to(dtype)
    whole = buffer[start : start + numel * stride : stride]
    generator = torch.cuda.default_generators[device.index]
    generator.manual_seed(1234)
    seed, offset = generator.initial_seed(), generator.get_offset()
    expected, expected_mask = torch.ops.aten.native_dropout(whole, p, True)
    advanced, predicted = generator.get_offset() - offset, philox_increment(numel, device)
    if advanced != predicted:
        return f"{dtype} {numel} elements: the generator advanced {advanced}, the replica says {predicted}"
    cut = numel // 3 // 8 * 8
    # An aligned start, a short range ending inside a draw, and a start inside a draw (the per-element kernel).
    for first, last in ((0, cut), (cut, cut + 5), (cut + 5, numel)):
        # The rows keep the whole tensor's alignment and layout, as a micro-batch's input keeps the batch's.
        rows = whole[first:last] if stride == 1 and first == 0 else _same_alignment(whole, first, last, start, stride)
        output, mask = dropout_rows(rows, p, numel=numel, first=first, seed=seed, offset=offset)
        if not torch.equal(mask, expected_mask[first:last]):
            return f"{dtype} {numel} elements (start {start}, stride {stride}, p {p}): masks differ"
        if not torch.equal(
            output.view(-1).view(torch.uint8), expected[first:last].contiguous().view(-1).view(torch.uint8)
        ):
            return f"{dtype} {numel} elements (start {start}, stride {stride}, p {p}): outputs differ"
    return None


def _same_alignment(whole, first, last, start, stride):
    """``whole[first:last]`` copied into a buffer at ``whole``'s alignment and stride."""
    count = last - first
    buffer = torch.empty(start + count * stride, device=whole.device, dtype=whole.dtype)
    rows = buffer[start : start + count * stride : stride]
    rows.copy_(whole[first:last])
    return rows


@functools.cache
def replica_matches_device(device_index: int) -> bool:
    """Whether :func:`dropout_rows` draws ``native_dropout``'s masks, outputs and generator advance bit for bit on
    this device and torch build, over every layout branch, for fp32, bf16 and fp16. Runs once per device under a
    forked generator, so the run's own stream is untouched."""
    device = torch.device("cuda", device_index)
    with torch.random.fork_rng(devices=[device_index]):
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            for numel, start, stride in _PROBE_LAYOUTS:
                for p in _PROBE_PROBABILITIES:
                    finding = _probe_layout(device, dtype, numel, start, stride, p)
                    if finding is not None:
                        logger.warning(
                            "The micro-batches' dropout replica does not match native_dropout on %s (%s); "
                            "this run keeps one forward per micro-batch.",
                            torch.cuda.get_device_name(device),
                            finding,
                        )
                        return False
    return True
