#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


FINAL_ROUNDTRIP_RE = re.compile(
    r"final_int8_zlib_roundtrip_exact val_loss:(?P<val_loss>[-+0-9.eE]+) "
    r"val_bpb:(?P<val_bpb>[-+0-9.eE]+)"
)
SERIALIZED_RE = re.compile(
    r"(?:serialized_model_int8_zlib|Serialized model int8\+zlib):\s*(?P<quantized_bytes>\d+) bytes.*?"
    r"low_rank:(?P<low_rank_selected>\d+)/(?P<low_rank_candidates>\d+).*?"
    r"low_rank_bytes:(?P<low_rank_bytes>\d+)",
    re.IGNORECASE,
)
TOTAL_SIZE_RE = re.compile(r"Total submission size int8\+zlib:\s*(?P<total_submission_bytes>\d+) bytes")
FINAL_STEP_RE = re.compile(
    r"step:(?P<step>\d+)/(?P<iterations>\d+) val_loss:(?P<proxy_val_loss>[-+0-9.eE]+) "
    r"val_bpb:(?P<proxy_val_bpb>[-+0-9.eE]+) train_time:(?P<train_time_ms>\d+)ms"
)


def parse_assignments(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            raise ValueError(f"Empty env name in {item!r}")
        out[key] = value
    return out


def parse_sweeps(items: list[str]) -> list[tuple[str, list[str]]]:
    out: list[tuple[str, list[str]]] = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected KEY=v1,v2,..., got {item!r}")
        key, raw_values = item.split("=", 1)
        key = key.strip()
        values = [value.strip() for value in raw_values.split(",") if value.strip()]
        if not key or not values:
            raise ValueError(f"Invalid sweep item {item!r}")
        out.append((key, values))
    return out


def slugify(text: str, limit: int = 24) -> str:
    cleaned = "".join(ch.lower() if ch.isalnum() else "-" for ch in text)
    while "--" in cleaned:
        cleaned = cleaned.replace("--", "-")
    cleaned = cleaned.strip("-")
    return (cleaned or "x")[:limit]


def default_env_for_script(script_name: str) -> dict[str, str]:
    if script_name == "train_gpt_mlx.py":
        return {
            "ITERATIONS": "200",
            "WARMUP_STEPS": "5",
            "TRAIN_BATCH_TOKENS": "8192",
            "VAL_LOSS_EVERY": "0",
            "VAL_BATCH_SIZE": "65536",
            "VAL_MAX_TOKENS": "1048576",
            "TRAIN_LOG_EVERY": "50",
        }
    return {
        "ITERATIONS": "200",
        "MAX_WALLCLOCK_SECONDS": "0",
        "VAL_LOSS_EVERY": "0",
        "VAL_BATCH_SIZE": "524288",
        "VAL_MAX_TOKENS": "1048576",
        "TRAIN_LOG_EVERY": "50",
    }


def make_run_id(prefix: str, index: int, combo: dict[str, str]) -> str:
    parts = [slugify(prefix, limit=32), f"{index:02d}"]
    for key, value in combo.items():
        parts.append(f"{slugify(key, limit=18)}-{slugify(value, limit=18)}")
    return "_".join(parts)[:120]


def read_metrics(log_path: Path) -> dict[str, object]:
    if not log_path.is_file():
        return {"log_missing": True}
    text = log_path.read_text(encoding="utf-8", errors="replace")
    metrics: dict[str, object] = {"log_missing": False}

    roundtrip_match = None
    for match in FINAL_ROUNDTRIP_RE.finditer(text):
        roundtrip_match = match
    if roundtrip_match is not None:
        metrics["final_val_loss"] = float(roundtrip_match.group("val_loss"))
        metrics["final_val_bpb"] = float(roundtrip_match.group("val_bpb"))

    serialized_match = None
    for match in SERIALIZED_RE.finditer(text):
        serialized_match = match
    if serialized_match is not None:
        metrics["quantized_bytes"] = int(serialized_match.group("quantized_bytes"))
        metrics["low_rank_selected"] = int(serialized_match.group("low_rank_selected"))
        metrics["low_rank_candidates"] = int(serialized_match.group("low_rank_candidates"))
        metrics["low_rank_bytes"] = int(serialized_match.group("low_rank_bytes"))

    total_size_match = None
    for match in TOTAL_SIZE_RE.finditer(text):
        total_size_match = match
    if total_size_match is not None:
        metrics["total_submission_bytes"] = int(total_size_match.group("total_submission_bytes"))

    final_step_match = None
    for match in FINAL_STEP_RE.finditer(text):
        final_step_match = match
    if final_step_match is not None:
        metrics["proxy_val_loss"] = float(final_step_match.group("proxy_val_loss"))
        metrics["proxy_val_bpb"] = float(final_step_match.group("proxy_val_bpb"))
        metrics["train_time_ms"] = int(final_step_match.group("train_time_ms"))
        metrics["step"] = int(final_step_match.group("step"))
        metrics["iterations"] = int(final_step_match.group("iterations"))

    return metrics


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def print_summary(rows: list[dict[str, object]]) -> None:
    successful = [row for row in rows if row.get("exit_code") == 0 and isinstance(row.get("final_val_bpb"), float)]
    if not successful:
        print("No successful runs with parsed final_val_bpb yet.")
        return
    ranked = sorted(successful, key=lambda row: float(row["final_val_bpb"]))
    print("\nRanked by final_val_bpb:")
    for row in ranked:
        print(
            f"{row['run_id']}: final_val_bpb={row['final_val_bpb']:.6f} "
            f"quantized_bytes={row.get('quantized_bytes', 'n/a')} "
            f"low_rank={row.get('low_rank_selected', 'n/a')}/{row.get('low_rank_candidates', 'n/a')} "
            f"elapsed_s={row.get('elapsed_s', 'n/a')}"
        )


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run local Parameter Golf sweeps and summarize the logs.")
    parser.add_argument(
        "--python",
        default=".venv/bin/python",
        help="Python interpreter to use for each run.",
    )
    parser.add_argument(
        "--script",
        default="train_gpt_mlx.py",
        help="Training script to run for each sweep point.",
    )
    parser.add_argument(
        "--run-prefix",
        default="proxy",
        help="Prefix used when generating RUN_ID values.",
    )
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Base env assignment applied to every run.",
    )
    parser.add_argument(
        "--sweep",
        action="append",
        default=[],
        metavar="KEY=v1,v2,...",
        help="Cartesian-product sweep assignment.",
    )
    parser.add_argument(
        "--out-dir",
        default="logs/sweeps",
        help="Directory for the JSONL/CSV summaries.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the planned runs without executing them.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop after the first failing run.",
    )
    return parser


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    script_path = (repo_root / args.script).resolve()
    python_path = (repo_root / args.python) if not os.path.isabs(args.python) else Path(args.python)
    if not script_path.is_file():
        raise FileNotFoundError(f"Script not found: {script_path}")
    if not python_path.is_file():
        raise FileNotFoundError(f"Python interpreter not found: {python_path}")

    base_env = parse_assignments(args.env)
    sweeps = parse_sweeps(args.sweep)
    sweep_keys = [key for key, _ in sweeps]
    sweep_value_sets = [values for _, values in sweeps]
    combinations = list(itertools.product(*sweep_value_sets)) if sweeps else [()]

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    summary_dir = (repo_root / args.out_dir).resolve()
    summary_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = summary_dir / f"{timestamp}_{slugify(args.run_prefix, limit=32)}.jsonl"
    csv_path = summary_dir / f"{timestamp}_{slugify(args.run_prefix, limit=32)}.csv"

    results: list[dict[str, object]] = []
    defaults = default_env_for_script(script_path.name)

    for index, values in enumerate(combinations, start=1):
        combo = {key: value for key, value in zip(sweep_keys, values)}
        run_id = make_run_id(args.run_prefix, index, combo)

        env = os.environ.copy()
        for key, value in defaults.items():
            env.setdefault(key, value)
        env.update(base_env)
        env.update(combo)
        env["RUN_ID"] = run_id
        env.setdefault("PYTHONUNBUFFERED", "1")
        env.setdefault("PYTHONPYCACHEPREFIX", "/tmp/pycache")

        log_dir = repo_root / env.get("OUT_DIR", "logs")
        log_path = log_dir / f"{run_id}.txt"
        cmd = [str(python_path), str(script_path)]

        print(f"\n=== Run {index}/{len(combinations)}: {run_id} ===")
        if combo:
            for key, value in combo.items():
                print(f"{key}={value}")
        else:
            print("No sweep axes provided; running a single point.")
        print("Command:", " ".join(cmd))

        result: dict[str, object] = {
            "run_id": run_id,
            "script": script_path.name,
            "log_path": str(log_path),
            "exit_code": None,
        }
        for key, value in combo.items():
            result[f"env_{key}"] = value

        if args.dry_run:
            result["exit_code"] = 0
            result["dry_run"] = True
            results.append(result)
            with jsonl_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(result, sort_keys=True) + "\n")
            continue

        start = time.perf_counter()
        completed = subprocess.run(cmd, cwd=repo_root, env=env, check=False)
        elapsed_s = time.perf_counter() - start
        result["exit_code"] = completed.returncode
        result["elapsed_s"] = round(elapsed_s, 3)
        result.update(read_metrics(log_path))
        results.append(result)
        with jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result, sort_keys=True) + "\n")
        write_csv(csv_path, results)

        if completed.returncode != 0:
            print(f"Run failed with exit code {completed.returncode}: {run_id}")
            if args.stop_on_error:
                break

    write_csv(csv_path, results)
    print(f"\nWrote summaries to {jsonl_path} and {csv_path}")
    print_summary(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
