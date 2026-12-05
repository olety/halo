"""Text row processors: the chat render and tokenization a coordinated map runs over a text corpus, per row or per
batch."""

import functools
import hashlib
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pyarrow as pa
from datasets import Dataset, DatasetInfo, Features, List, Value
from transformers import PreTrainedTokenizer

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.model_loading.byte_level_bpe import ByteLevelBpeEncoder
from halo.model_loading.tokenizer_backend import encode_texts
from halo.models.introspection.context_window import is_bounded_length

# The integer types datasets gives a text row's lists when the source has no column of the same name, its narrow
# defaults for these names. Fixed, so a map worker whose rows all drop writes them too.
TEXT_ROW_VALUE_TYPES = {"input_ids": "int32", "attention_mask": "int8"}
# At most this many characters per tokenizer call, so a batch of long documents holds a bounded number of ids before
# its rows are cut to length.
_ENCODE_CHARACTER_BUDGET = 1 << 20

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    return tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed."""
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    tokenize_row = functools.partial(tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs)

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if len(tokenized["input_ids"]) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def build_text_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Row map for raw-text (pretraining) documents: a trailing EOS per document so packing keeps boundaries, the typed
    rejection row for empty text. ``truncate=False`` when packing leaves the overflow to the strategy (``bfd_split``
    keeps it, ``bfd`` drops it)."""
    eos_id = tokenizer.eos_token_id

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        text = row.get(text_field)
        if not isinstance(text, str) or not text:
            return build_rejection_row()
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        add_eos = append_eos and eos_id is not None
        # Reserve the last slot for EOS before appending, so an at/over-max_length doc keeps its EOS.
        if truncate:
            cap = max_length - 1 if add_eos else max_length
            if len(ids) > cap:
                ids = ids[:cap]
        if add_eos:
            ids = ids + [eos_id]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    return process_row


def build_text_row_features(value_types: dict[str, str]) -> Features:
    """The text batch map's features: each column a list of its integer type in ``value_types``."""
    return Features({name: List(Value(dtype)) for name, dtype in value_types.items()})


def _character_bounded_chunks(texts: list[str], budget: int) -> Iterator[list[str]]:
    """Consecutive runs of ``texts``, each of at most ``budget`` characters or a single longer text."""
    start, size = 0, 0
    for end, text in enumerate(texts):
        if end > start and size + len(text) > budget:
            yield texts[start:end]
            start, size = end, 0
        size += len(text)
    if start < len(texts):
        yield texts[start:]


def _text_rows_table(input_ids: pa.ListArray | pa.ChunkedArray, value_types: dict[str, str]) -> pa.Table:
    """The text map's table of ``input_ids`` (an array, or its chunks kept as chunks); each chunk's all-ones mask shares
    its offsets and one buffer of ones, and never passes through Python."""
    schema = build_text_row_features(value_types).arrow_schema
    chunks = input_ids.chunks if isinstance(input_ids, pa.ChunkedArray) else [input_ids]
    size = max((len(chunk.values) for chunk in chunks), default=0)
    ones = pa.array(np.ones(size, np.dtype(value_types["attention_mask"])))
    masks = [pa.ListArray.from_arrays(chunk.offsets, ones.slice(0, len(chunk.values))) for chunk in chunks]
    columns = [pa.chunked_array(chunks, schema.field(0).type), pa.chunked_array(masks, schema.field(1).type)]
    return pa.Table.from_arrays(columns, schema=schema)


def _encoded_lists(pieces: list[tuple[np.ndarray, np.ndarray]], value_types: dict[str, str]) -> pa.ChunkedArray:
    """The rows of :meth:`ByteLevelBpeEncoder.encode_column` pieces, one chunk each, neither copied nor passed through
    Python."""
    ids_type = build_text_row_features(value_types).arrow_schema.field("input_ids").type
    lists = [
        pa.ListArray.from_arrays(pa.array(at, pa.int32()), pa.array(ids, ids_type.value_type)) for ids, at in pieces
    ]
    return pa.chunked_array(lists, type=ids_type)


def _tokenize_text_batch(
    batch: dict[str, list],
    tokenizer: PreTrainedTokenizer,
    text_field: str,
    eos: list[int],
    cap: int | None,
    value_types: dict[str, str],
    byte_level_bpe_encoder: ByteLevelBpeEncoder | None = None,
) -> pa.Table:
    """The batch's kept rows as an Arrow table; ``byte_level_bpe_encoder``'s ids never pass through Python. A batch
    without ``text_field`` keeps no row."""
    texts = [text for text in batch.get(text_field) or () if isinstance(text, str) and text]
    chunks = _character_bounded_chunks(texts, _ENCODE_CHARACTER_BUDGET)
    if byte_level_bpe_encoder is None:
        rows = [row for chunk in chunks for ids in encode_texts(tokenizer, chunk) if (row := ids[:cap] + eos)]
        ids_type = build_text_row_features(value_types).arrow_schema.field("input_ids").type
        return _text_rows_table(pa.array(rows, type=ids_type), value_types)
    pieces = [
        piece
        for chunk in chunks
        for piece in byte_level_bpe_encoder.encode_column(pa.array(chunk, pa.large_string()), eos, cap, 1)
    ]
    return _text_rows_table(_encoded_lists(pieces, value_types), value_types)


def _eos_and_cap(tokenizer: PreTrainedTokenizer, max_length: int, append_eos: bool, truncate: bool):
    eos = [tokenizer.eos_token_id] if append_eos and tokenizer.eos_token_id is not None else []
    # Reserve the last slot for EOS before appending, so an at/over-max_length doc keeps its EOS.
    return eos, (max_length - len(eos) if truncate else None)


def build_text_batch_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
    byte_level_bpe_encoder: ByteLevelBpeEncoder | None = None,
) -> Callable[[dict[str, list]], pa.Table]:
    """Batched map for raw-text (pretraining) documents: each text encoded as the tokenizer's call on it alone, a
    trailing EOS per document so packing keeps boundaries. A non-string or empty text, or one left with no token, yields
    no row, so the map needs no filter after it. ``truncate=False`` when packing leaves the overflow to the strategy
    (``bfd_split`` keeps it, ``bfd`` drops it). The map takes :func:`build_text_row_features` of
    :data:`TEXT_ROW_VALUE_TYPES`. Given ``byte_level_bpe_encoder``, the rows encode through it."""
    eos, cap = _eos_and_cap(tokenizer, max_length, append_eos, truncate)
    return functools.partial(
        _tokenize_text_batch,
        tokenizer=tokenizer,
        text_field=text_field,
        eos=eos,
        cap=cap,
        value_types=dict(TEXT_ROW_VALUE_TYPES),
        byte_level_bpe_encoder=byte_level_bpe_encoder,
    )


def bake_text_rows(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    byte_level_bpe_encoder: ByteLevelBpeEncoder,
    max_length: int,
    text_field: str,
    append_eos: bool,
    truncate: bool,
    threads: int,
    allocate: Callable[[int, type], np.ndarray] | None = None,
) -> Dataset:
    """The rows :func:`build_text_batch_processor`'s map writes for ``dataset`` (no selection of rows), in memory, from
    one call of ``byte_level_bpe_encoder`` on ``threads`` threads over the Arrow buffers of ``text_field``, its ids and
    offsets in ``allocate``'s buffers where it is given. Fingerprinted by the input's, the encoder's serialization
    and the knobs."""
    eos, cap = _eos_and_cap(tokenizer, max_length, append_eos, truncate)
    pieces = byte_level_bpe_encoder.encode_column(dataset.data.column(text_field), eos, cap, threads, allocate)
    table = _text_rows_table(_encoded_lists(pieces, TEXT_ROW_VALUE_TYPES), TEXT_ROW_VALUE_TYPES)
    info = DatasetInfo(features=build_text_row_features(TEXT_ROW_VALUE_TYPES))
    key = f"{dataset._fingerprint}|{byte_level_bpe_encoder.identity}|{text_field}|{eos}|{cap}"
    return Dataset(table, info=info, fingerprint=hashlib.md5(key.encode()).hexdigest())
