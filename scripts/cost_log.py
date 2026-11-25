"""Cost log and budget guard for paid GPU runs (`results/cost_log.csv`).

Usage (from the repo root):
  python scripts/cost_log.py total
  python scripts/cost_log.py check --config configs/grpo.yaml        exit 3 if over MAX_USD
  python scripts/cost_log.py append --start ISO --end ISO --arm grpo --seed 0 --job run_arm \
      [--phase 07] [--pod-id ID] [--gpu-type NAME] [--notes TEXT]
  python scripts/cost_log.py merge --from POD_COPY.csv          add the pod's new rows
  python scripts/cost_log.py overhead --pod-id ID --start ISO --end ISO
  python scripts/cost_log.py cap --pod-id ID --start ISO [--reserve-usd 0.5]   effective MAX_USD

Rows: job rows (one per run_arm.sh invocation or other GPU job, written on the pod) plus one
`pod_overhead` row per pod session, written when the pod stops, for the session time no
job row covers (setup, idle, debugging). Together they sum to the session's cost without
double counting. Copy the pod's log back with `merge`, never by overwriting the file.

The guard refuses a run when the logged total plus a conservative estimate for this run
(`estimated_gpu_hours` from the arm config x GPU_USD_PER_HOUR x ESTIMATE_MARGIN) exceeds
MAX_USD. MAX_USD and GPU_USD_PER_HOUR come from the environment or `.env` (non-secret).
`COST_LOG` overrides the log path (tests). During a queued session, `cap` gives the MAX_USD to
pass to the next run: MAX_USD minus the session time not yet logged and a reserve for copying
results back, so the guard also counts the overhead that is only logged when the pod stops.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config, load_env, settings  # noqa: E402

COLUMNS = [
    "start_utc",
    "end_utc",
    "phase",
    "job",
    "arm",
    "seed",
    "pod_id",
    "gpu_type",
    "usd_per_hour",
    "gpu_hours",
    "usd",
    "notes",
]
ESTIMATE_MARGIN = 1.3  # measured step times varied by about 30% between runs
BLOCKED_EXIT = 3


def default_log() -> Path:
    """The cost log path (`COST_LOG` overrides it)."""
    return Path(os.environ.get("COST_LOG", ROOT / "results" / "cost_log.csv"))


def total_usd(log: Path) -> float:
    """Sum of the `usd` column; rows without a number count as zero."""
    if not log.exists():
        return 0.0
    total = 0.0
    with log.open(newline="") as f:
        for row in csv.DictReader(f):
            try:
                total += float(row.get("usd") or 0)
            except ValueError:
                continue
    return total


def estimate_usd(cfg: dict[str, Any], usd_per_hour: float) -> float:
    """Conservative cost of one run of this arm."""
    if "estimated_gpu_hours" not in cfg:
        raise ValueError("config has no estimated_gpu_hours")
    return float(cfg["estimated_gpu_hours"]) * usd_per_hour * ESTIMATE_MARGIN


def check_budget(log: Path, estimate: float, max_usd: float) -> tuple[bool, str]:
    """(ok, message): ok is False when logged spend plus the estimate exceeds max_usd."""
    spent = total_usd(log)
    ok = spent + estimate <= max_usd
    verdict = "OK" if ok else "BLOCKED"
    msg = (
        f"{verdict}: logged ${spent:.2f} + estimate ${estimate:.2f} = ${spent + estimate:.2f}"
        f" vs MAX_USD ${max_usd:.2f}"
    )
    return ok, msg


def _hours(start: str, end: str) -> float:
    parse = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00"))  # noqa: E731
    return max((parse(end) - parse(start)).total_seconds(), 0.0) / 3600


def append_row(log: Path, *, start: str, end: str, usd_per_hour: float, **fields: str) -> None:
    """Append one run's row; gpu_hours and usd are computed from the times and the rate."""
    hours = _hours(start, end)
    row = {c: "" for c in COLUMNS}
    row.update({k: v for k, v in fields.items() if k in row})
    row.update(
        start_utc=start,
        end_utc=end,
        usd_per_hour=f"{usd_per_hour:g}",
        gpu_hours=f"{hours:.3f}",
        usd=f"{hours * usd_per_hour:.2f}",
    )
    new = not log.exists() or log.stat().st_size == 0
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)


def read_rows(log: Path) -> list[dict[str, str]]:
    """All rows of a cost log (empty when the file is missing)."""
    if not log.exists():
        return []
    with log.open(newline="") as f:
        return list(csv.DictReader(f))


def _key(row: dict[str, str]) -> tuple[str, ...]:
    return tuple(row.get(c, "") for c in ("start_utc", "job", "arm", "seed", "pod_id"))


def merge(log: Path, other: Path) -> int:
    """Append rows of `other` (for example the pod's copy) that `log` lacks; returns the count."""
    have = {_key(r) for r in read_rows(log)}
    new = [r for r in read_rows(other) if _key(r) not in have]
    new_file = not log.exists() or log.stat().st_size == 0
    with log.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        if new_file:
            w.writeheader()
        for r in new:
            w.writerow({c: r.get(c, "") for c in COLUMNS})
    return len(new)


def overhead_hours(log: Path, pod_id: str, start: str, end: str) -> float:
    """Pod-session hours not covered by this pod's job rows (any job except pod_overhead)
    that start inside [start, end]."""
    session = _hours(start, end)
    runs = sum(
        float(r.get("gpu_hours") or 0)
        for r in read_rows(log)
        if r.get("job") not in ("pod_overhead", "")
        and r.get("pod_id") == pod_id
        and start <= r.get("start_utc", "") <= end
    )
    return max(session - runs, 0.0)


def effective_cap(
    log: Path, max_usd: float, rate: float, pod_id: str, start: str, now: str, reserve: float
) -> float:
    """MAX_USD minus this session's unlogged overhead (at `rate`) and a reserve."""
    return max_usd - overhead_hours(log, pod_id, start, now) * rate - reserve


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("total", "check", "append", "merge", "overhead", "cap"):
        p = sub.add_parser(name)
        p.add_argument("--log", type=Path, default=None)
    sub.choices["check"].add_argument("--config", required=True)
    sub.choices["merge"].add_argument("--from", dest="other", type=Path, required=True)
    oh = sub.choices["overhead"]
    for flag in ("--pod-id", "--start", "--end"):
        oh.add_argument(flag, required=True)
    oh.add_argument("--gpu-type", default="")
    oh.add_argument("--phase", default="")
    oh.add_argument(
        "--notes", default="pod session time not covered by job rows (setup, idle, debugging)"
    )
    cap = sub.choices["cap"]
    cap.add_argument("--pod-id", required=True)
    cap.add_argument("--start", required=True)
    cap.add_argument("--reserve-usd", type=float, default=0.5)
    ap = sub.choices["append"]
    for flag in ("--start", "--end", "--arm", "--seed", "--job"):
        ap.add_argument(flag, required=True)
    for flag in ("--phase", "--pod-id", "--gpu-type", "--notes"):
        ap.add_argument(flag, default="")
    args = parser.parse_args(argv)
    load_env()
    s = settings()
    log = args.log or default_log()
    if args.cmd == "total":
        print(f"logged total: ${total_usd(log):.2f} (MAX_USD ${s.max_usd:.2f})")
        return 0
    if args.cmd == "check":
        estimate = estimate_usd(load_config(args.config), s.gpu_usd_per_hour)
        ok, msg = check_budget(log, estimate, s.max_usd)
        print(msg)
        return 0 if ok else BLOCKED_EXIT
    if args.cmd == "cap":
        now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        cap_usd = effective_cap(
            log, s.max_usd, s.gpu_usd_per_hour, args.pod_id, args.start, now, args.reserve_usd
        )
        print(f"{cap_usd:.2f}")
        return 0
    if args.cmd == "merge":
        print(f"merged {merge(log, args.other)} new rows; total ${total_usd(log):.2f}")
        return 0
    if args.cmd == "overhead":
        hours = overhead_hours(log, args.pod_id, args.start, args.end)
        rate = s.gpu_usd_per_hour
        row = {c: "" for c in COLUMNS}
        row.update(
            start_utc=args.start,
            end_utc=args.end,
            phase=args.phase,
            job="pod_overhead",
            pod_id=args.pod_id,
            gpu_type=args.gpu_type,
            usd_per_hour=f"{rate:g}",
            gpu_hours=f"{hours:.3f}",
            usd=f"{hours * rate:.2f}",
            notes=args.notes,
        )
        new_file = not log.exists() or log.stat().st_size == 0
        with log.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            if new_file:
                w.writeheader()
            w.writerow(row)
        print(f"logged pod overhead {hours:.3f} h; total ${total_usd(log):.2f}")
        return 0
    append_row(
        log,
        start=args.start,
        end=args.end,
        usd_per_hour=s.gpu_usd_per_hour,
        phase=args.phase,
        job=args.job,
        arm=args.arm,
        seed=args.seed,
        pod_id=args.pod_id,
        gpu_type=args.gpu_type,
        notes=args.notes,
    )
    print(f"logged {args.arm} seed {args.seed}: ${total_usd(log):.2f} total")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
