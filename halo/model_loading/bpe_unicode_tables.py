"""The two-stage Unicode 16.0.0 tables byte_level_bpe.c reads: per class set its Split regexes use ("qwen2"; "cased",
o200k's and Tekken's), a class per code point in the low bits and NFC_UNSAFE in bit 7; and the NFC quick check's
(byte_level_bpe.h, BPE_NFC_CHECK_*). stage1 holds a block index per 256 code points (4,352 B), stage2 its blocks of
256 B. Generated from the Unicode Character Database 16.0.0, zlib-compressed; checked on load."""

import base64
import functools
import hashlib
import zlib

STAGE1_LEN = 4352
# Per class set: its stage2 blocks and the SHA-256 of stage1 + stage2.
_SHAPES = {
    "qwen2": (140, "6f09af94b5ff3fb74305c59840873e82de5903dd913aff7baaec195494f4c4fe"),
    "cased": (145, "7995995aba78753e9cf85e538ea896a941395c9b374ff99db9c1b7d2d84e6894"),
}
_BLOBS_B64 = {
    "qwen2": (
        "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"
    ),
    "cased": (
        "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"
    ),
}


# The NFC quick check's table: per code point the rank of its canonical combining class (bits 0-6) and whether it
# fails the check (bit 7: NFC_Quick_Check not Yes, a decomposition starting with such a code point or a non-starter,
# unassigned); its stage2 blocks and the SHA-256 of stage1 + stage2.
_NFC_CHECK_SHAPE = (148, "4e05d1dbe7bf31268efda54f2f58844a2f64f0439addaf152b3ebb7bc3805b68")
_NFC_CHECK_B64 = (
    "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"
)


@functools.cache
def load_unicode_tables(classes: str) -> tuple[bytes, bytes, int]:
    """``(stage1, stage2, blocks)`` of the class set ``classes``; raises ValueError where the decompressed tables are
    not the ones generated."""
    blocks, sha256 = _SHAPES[classes]
    raw = zlib.decompress(base64.b64decode(_BLOBS_B64[classes]))
    if len(raw) != STAGE1_LEN + 256 * blocks or hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"the {classes} Unicode class tables do not match their checksum")
    return raw[:STAGE1_LEN], raw[STAGE1_LEN:], blocks


@functools.cache
def load_nfc_check_table() -> tuple[bytes, bytes, int]:
    """``(stage1, stage2, blocks)`` of the NFC quick check; raises ValueError where the decompressed table is not the one
    generated."""
    blocks, sha256 = _NFC_CHECK_SHAPE
    raw = zlib.decompress(base64.b64decode(_NFC_CHECK_B64))
    if len(raw) != STAGE1_LEN + 256 * blocks or hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("the NFC quick-check table does not match its checksum")
    return raw[:STAGE1_LEN], raw[STAGE1_LEN:], blocks
