"""Read and score retained MXFP4×MXFP8 measurements."""

import gzip
import json


def load_probe(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_text())
