"""The content signature of a fast tokenizer's serialized backend: an md5 prefix of its JSON without the per-call
padding and truncation, keys sorted. Run as a script by the same interpreter, it signs for its parent: it reads
serializations from stdin (an 8-byte little-endian length, then UTF-8) and writes each signature, 16 hex digits and a
newline, to stdout. It imports nothing of the package, so it starts in milliseconds and holds a GIL of its own."""

import hashlib
import json
import struct
import sys
from typing import BinaryIO

# Per-call state a fast tokenizer's serialized backend carries (any call with ``truncation=``/``padding=`` rewrites
# it): hashed, it would key on the last call and split the writer rank from its peers.
PER_CALL_BACKEND_STATE = ("padding", "truncation")


def parsed_content_signature(state: dict) -> str:
    """The signature of a serialization already parsed; drops its per-call keys from ``state``."""
    for key in PER_CALL_BACKEND_STATE:
        state.pop(key, None)
    return hashlib.md5(json.dumps(state, sort_keys=True).encode()).hexdigest()[:16]


def content_signature(serialized: str) -> str:
    return parsed_content_signature(json.loads(serialized))


def serve(source: BinaryIO, sink: BinaryIO) -> None:
    """Signs every serialization ``source`` holds, in order, until it ends."""
    while header := source.read(8):
        (size,) = struct.unpack("<Q", header)
        sink.write(content_signature(source.read(size).decode()).encode() + b"\n")
        sink.flush()


if __name__ == "__main__":
    serve(sys.stdin.buffer, sys.stdout.buffer)
