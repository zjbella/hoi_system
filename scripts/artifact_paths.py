"""Resolve identities from archived runs without rewriting the recorded bytes."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "outputs" / "history"
OLD = {"hoi_" + name: name for name in ("hand", "bank", "exec", "aligned", "loop", "rollout_bc")}


def artifact_path(value):
    path = Path(value)
    # Records may be copied to a different workspace. Match only the known
    # absolute workspace prefix and the outputs subtree, never by basename.
    if path.is_absolute() and ".." not in path.parts:
        parts = path.parts
        for i, part in enumerate(parts[:-2]):
            if part != "zhangjin" or parts[i + 2] != "outputs":
                continue
            run = OLD.get(parts[i + 1])
            if run:
                return HISTORY / run / Path(*parts[i + 3:])
    return path


def verify_identity(record, actual):
    import hashlib

    digest, recorded, *mode = Path(record).read_text().strip().split()
    ckpt = Path(actual).resolve(strict=True)
    if mode != ["wrist", "21", "weave"] or not artifact_path(recorded).samefile(ckpt):
        raise ValueError("Controller or physics profile mismatch")
    with ckpt.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("Controller checksum mismatch")


if __name__ == "__main__":
    import sys

    verify_identity(*sys.argv[1:])
