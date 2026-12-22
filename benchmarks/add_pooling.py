"""Copy a GGUF file of a Qwen2 model and mark it as an embedding model.

The file of jina-code-embeddings-0.5b does not say how to make one embedding out of the numbers
for every token, so Ollama refuses to calculate embeddings. The authors require the numbers of
the last token. The script adds this setting, the weights stay the same.

Usage: python benchmarks/add_pooling.py source.gguf target.gguf
"""

import shutil
import struct
import sys
from typing import BinaryIO

KEY = b"qwen2.pooling_type"
LAST_TOKEN = 3

# Types of values in the format: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
UINT32, STRING, ARRAY = 4, 8, 9


def read(file: BinaryIO, code: str) -> int:
    return struct.unpack("<" + code, file.read(struct.calcsize("<" + code)))[0]


def read_string(file: BinaryIO) -> bytes:
    return file.read(read(file, "Q"))


def skip_value(file: BinaryIO, kind: int) -> None:
    if kind == STRING:
        read_string(file)
    elif kind == ARRAY:
        item, count = read(file, "I"), read(file, "Q")
        for _ in range(count):
            skip_value(file, item)
    else:
        file.seek(SIZES[kind], 1)


def add_pooling(source: str, target: str) -> None:
    with open(source, "rb") as file, open(target, "wb") as out:
        if file.read(4) != b"GGUF":
            sys.exit(f"{source} is not a GGUF file")
        version, tensors, pairs = read(file, "I"), read(file, "Q"), read(file, "Q")
        start = file.tell()
        alignment = 32
        for _ in range(pairs):
            key, kind = read_string(file), read(file, "I")
            if key == KEY:
                sys.exit(f"{source} already has this setting")
            if key == b"general.alignment":
                alignment = read(file, "I")
            else:
                skip_value(file, kind)
        pairs_end = file.tell()
        for _ in range(tensors):
            read_string(file)
            file.seek(8 * read(file, "I") + 12, 1)  # the shape, the type and the offset
        tensors_end = file.tell()

        out.write(b"GGUF" + struct.pack("<IQQ", version, tensors, pairs + 1))
        file.seek(start)
        out.write(file.read(pairs_end - start))
        out.write(struct.pack("<Q", len(KEY)) + KEY + struct.pack("<II", UINT32, LAST_TOKEN))
        out.write(file.read(tensors_end - pairs_end))
        # The weights begin at a multiple of the alignment in both files.
        out.write(b"\0" * (-out.tell() % alignment))
        file.seek(tensors_end + -tensors_end % alignment)
        shutil.copyfileobj(file, out, 1 << 24)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    add_pooling(sys.argv[1], sys.argv[2])
