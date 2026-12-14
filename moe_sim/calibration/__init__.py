"""Reproducible split generation and native Grouped GEMM collection."""

import gzip
import json
from pathlib import Path


def native_args(binary, spec, samples=12, counter=False, trace=False):
    args = [
        str(Path(binary).resolve()),
        "--hist",
        ",".join(map(str, spec["histogram"])),
        "--n",
        str(spec["n"]),
        "--k",
        str(spec["k"]),
        "--samples",
        str(samples),
    ]
    for name in ("mode", "mapping", "workers", "cache", "banks", "shared_weight"):
        if name in spec:
            value = int(spec[name]) if name == "shared_weight" else spec[name]
            args.extend(("--" + name.replace("_", "-"), str(value)))
    if "activation_groups" in spec:
        args.extend(("--activation-groups", str(spec["activation_groups"])))
    if spec.get("shared_activation"):
        args.extend(("--shared-activation", "1"))
    if spec.get("mask_output"):
        args.extend(("--mask-output", "1"))
    if "execution" in spec:
        execution = spec["execution"]
        args.extend(
            (
                "--sequence",
                ",".join(map(str, execution["weight_sequence"])),
                "--repeats",
                str(execution["repeats"]),
                "--warmup-cycles",
                str(execution["warmup_cycles"]),
                "--reuse-activation",
                str(int(execution["reuse_activation"])),
            )
        )
    if counter:
        args.extend(("--counter", "1"))
    if trace:
        args.extend(("--trace", "1"))
    return args


def evidence_path(path):
    """Resolve logical JSONL paths, keeping calibration hashes independent of gzip."""
    path = Path(path)
    if path.suffix == ".jsonl":
        compressed = path.with_suffix(".jsonl.gz")
        if compressed.exists():
            if path.exists():
                raise ValueError(f"duplicate evidence: {path} and {compressed}")
            return compressed
    return path


def evidence_digest(path):
    from hashlib import sha256

    path = Path(path)
    actual = evidence_path(path)
    data = actual.read_bytes()
    return sha256(gzip.decompress(data) if path != actual else data).hexdigest()


def panels(root, pattern):
    """Return each logical JSONL name once, in stable order."""
    return sorted(set(root.glob(pattern)) | {p.with_suffix("") for p in root.glob(pattern + ".gz")})


def read_rows(path):
    path = evidence_path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]
