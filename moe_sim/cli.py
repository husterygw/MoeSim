"""Command-line entry points for offline evidence and prediction."""

import argparse
import json
from pathlib import Path

from .diagnostics import register


def read(path):
    return json.loads(Path(path).read_text())


def emit(value, target):
    serialized = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if not target:
        print(serialized, end="")
        return
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialized)


def parser():
    argument = argparse.ArgumentParser(prog="moe-sim")
    register(argument.add_subparsers(dest="command", required=True))
    return argument


def main():
    args = parser().parse_args()
    if getattr(args, "solver", "resource_ref") == "resource_fast":
        from .fast import dispatch, migrate
    else:
        from .diagnostics import dispatch
        from .migration.ported import migrate
    if args.action == "migrate":
        value = migrate(read(args.workload), read(args.target), sensitivity=args.sensitivity)
    else:
        value = dispatch(args)
    emit(value, args.out)


if __name__ == "__main__":
    main()
