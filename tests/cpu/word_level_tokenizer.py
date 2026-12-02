"""A stock fast tokenizer built in memory, for CPU tests of the raw-text encode that need no cached hub tokenizer."""

from collections.abc import Sequence

from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast


def build_word_level_tokenizer(
    words: Sequence[str], with_eos: bool = True, first_id: int = 2, special_tokens: Sequence[str] = ()
) -> PreTrainedTokenizerFast:
    """A word-level tokenizer over ``words``, ids from ``first_id`` (0 ``[UNK]``, 1 ``</s>``): whitespace splits, so blank
    text has no id. Each of ``special_tokens`` is added as a special token, outside the vocabulary, so split it encodes
    as ``[UNK]``."""
    vocab = {"[UNK]": 0, "</s>": 1, **{word: index + first_id for index, word in enumerate(words)}}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", eos_token="</s>" if with_eos else None
    )
    tokenizer.add_tokens(list(special_tokens), special_tokens=True)
    return tokenizer
