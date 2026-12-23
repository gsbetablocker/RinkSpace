"""CPU-only local refinement. Parsing top-level CLI options must not import the solver."""

import json
from pathlib import Path
import sys


def add_parser(commands):
    cli = commands.add_parser(
        "local-refine", help="Audit existing evidence and recompose saved local controls"
    )
    stages = cli.add_subparsers(dest="stage", required=True)
    for stage, files in (
        ("inspect", ["binding"]),
        ("materials", ["requests"]),
        ("scan", ["observations", "policy"]),
        ("plan", ["review-input"]),
        ("propose", ["requests"]),
        ("compare", []),
        ("splice", []),
        ("review", []),
        ("verify", []),
        ("validate", ["records"]),
    ):
        p = stages.add_parser(stage)
        if stage == "inspect":
            p.add_argument("--read-only", action="store_true", required=True)
            p.add_argument("--out", type=Path, help="existing task directory; omitted for stdout-only")
        elif stage == "materials":
            p.add_argument("--out", type=Path, required=True)
        elif stage != "validate":
            p.add_argument("--run", type=Path, required=True)
        for name in files:
            p.add_argument("--" + name, type=Path, required=True)
        if stage == "validate":
            p.add_argument(
                "--roots", type=Path, help="map repo/data/task to absolute roots for hash checking"
            )
        if stage == "propose":
            p.add_argument("--workers", type=int, default=1)
        if stage == "compare":
            p.add_argument("--decisions", type=Path)
            p.add_argument("--vetoes", type=Path, help="Bound counterevidence, never a selection override")
        if stage == "splice":
            p.add_argument("--selection", type=Path)
        if stage == "review":
            p.add_argument("--view", choices=("crops-curves",), required=True)
        if stage == "verify":
            p.add_argument("--execute", action="store_true")
            p.add_argument("--scope", choices=("local", "full"), required=True)
            p.add_argument("--evidence", type=Path)
        if stage == "splice":
            p.add_argument(
                "--write-packet", action="store_true", help="also export a standalone motion package"
            )
        if stage not in ("validate", "materials"):
            p.add_argument("--resume", action="store_true")


def run(args):
    try:
        from .workflow import execute

        status, result = execute(args)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return status
    except (ImportError, FileNotFoundError) as exc:
        code, why = 3, str(exc)
    except (OSError, MemoryError) as exc:
        code, why = 4, str(exc)
    except (
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        OverflowError,
        ZeroDivisionError,
        AssertionError,
        RuntimeError,
        StopIteration,
    ) as exc:
        code, why = 2, str(exc)
    print(json.dumps(dict(stage=args.stage, error=why, exit=code), ensure_ascii=False), file=sys.stderr)
    return code
