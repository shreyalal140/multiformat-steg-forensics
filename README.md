# multiformat-steg-forensics
from __future__ import annotations

import hashlib
import math
import struct
from pathlib import Path
import numpy as np
from PIL import Image

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shannon_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)
    probs = counts[counts > 0] / len(data)
    return float(-np.sum(probs * np.log2(probs)))


def inspect_png(path: Path) -> dict:
    raw = path.read_bytes()
    return {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "size_bytes": len(raw),
        "magic_matches_png": raw.startswith(PNG_MAGIC),
        "entropy_bits_per_byte": round(shannon_entropy(raw), 4),
    }


def embed_png_lsb(cover_path: Path, out_path: Path, payload: bytes) -> None:
    img = Image.open(cover_path).convert("RGB")
    arr = np.array(img, dtype=np.uint8)
    flat = arr.reshape(-1)

    header = struct.pack(">I", len(payload))
    blob = header + payload
    bits = np.unpackbits(np.frombuffer(blob, dtype=np.uint8))

    if len(bits) > len(flat):
        raise ValueError("Payload exceeds PNG LSB capacity.")

    flat[: len(bits)] = (flat[: len(bits)] & 0xFE) | bits
    Image.fromarray(flat.reshape(arr.shape), mode="RGB").save(out_path, format="PNG")


def extract_png_lsb(stego_path: Path) -> bytes:
    img = Image.open(stego_path).convert("RGB")
    flat = np.array(img, dtype=np.uint8).reshape(-1)

    header_bits = flat[:32] & 1
    length = int(struct.unpack(">I", np.packbits(header_bits).tobytes())[0])

    total_bits = 32 + length * 8
    if total_bits > len(flat):
        raise ValueError("Invalid embedded payload length.")

    payload_bits = flat[32:total_bits] & 1
    return np.packbits(payload_bits).tobytes()
