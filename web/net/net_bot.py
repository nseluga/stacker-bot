"""
The site's net sidecar (stage plan `dashboard`, piece 4): a long-running process that Node starts
once and asks for a net's moves. Each request is one JSON line on stdin, {id, observation,
actions}; each reply is one JSON line on stdout, {id, index}, the row of the chosen action.

A net only understands the numbers encode.py makes from a position. The .onnx file freezes the
net, but the encoder runs live from the deployed source, so a later edit to encode.py could feed
an old net numbers that mean something else, with no error anywhere. To catch that, the exporter
stores a fingerprint of encode.py inside the .onnx (encoder_fingerprint), and the sidecar refuses
a net whose fingerprint differs from the encoder it would run with.

Needs only numpy and onnxruntime, no torch: the droplet has no torch.
"""

import hashlib
from pathlib import Path

import stacker.encode

# The name the encoder fingerprint is stored under in the .onnx file's metadata.
ENCODER_FINGERPRINT_KEY = "encoder_sha256"


def encoder_fingerprint():
    """
    Returns the SHA-256 hash of encode.py's bytes as a 64-character hex string. Any change to
    the file, even one character, gives a different hash. The file is the one Python imported,
    so on the droplet it is the deployed copy.
    """
    encoder_path = Path(stacker.encode.__file__)
    return hashlib.sha256(encoder_path.read_bytes()).hexdigest()
