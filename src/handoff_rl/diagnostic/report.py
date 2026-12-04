from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence


def atomic_write(path: Path, text: str) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _metrics(evaluations: Sequence[dict[str, Any]]) -> dict[str, int | float]:
    count = len(evaluations)
    default = sum(row["default_score"] for row in evaluations) / count
    oracle = sum(row["oracle_score"] for row in evaluations) / count
    group_count = sum(len(row["agent_has_signal"]) for row in evaluations)
    return {
        "examples": count,
        "agent_groups": group_count,
        "default_accuracy": default,
        "raw_dump_accuracy": sum(row["raw_dump_score"] for row in evaluations) / count,
        "raw_overflow_rate": sum(bool(row.get("raw_overflow", False)) for row in evaluations) / count,
        "oracle_accuracy": oracle,
        "handoff_gap": oracle - default,
        "example_signal_yield": sum(row["example_has_signal"] for row in evaluations) / count,
        "agent_signal_yield": sum(sum(row["agent_has_signal"]) for row in evaluations) / group_count,
    }


def write_summary(
    output_dir: Path, evaluations: Sequence[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    if not evaluations:
        raise ValueError("at least one evaluation is required")
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_level: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in evaluations:
        by_task[row["task"]].append(row)
        if row["level"] is not None:
            by_level[row["level"]].append(row)
    summary = {
        "overall": _metrics(evaluations),
        "by_task": {task: _metrics(rows) for task, rows in sorted(by_task.items())},
        "by_level": {str(level): _metrics(rows) for level, rows in sorted(by_level.items())},
    }
    atomic_write(output_dir / "summary.json", json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

    lines = [
        "# Silent Handoff Distortion",
        "",
        "| Slice | Examples | Default Pass@1 | Raw dump | Raw overflow | Frozen-evidence oracle | Handoff gap | Example signal | Agent signal |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    slices = [
        ("Overall", summary["overall"]),
        *((f"Task · {task}", stats) for task, stats in summary["by_task"].items()),
        *((f"Level · {level}", stats) for level, stats in summary["by_level"].items()),
    ]
    for label, stats in slices:
        label = label.replace("|", r"\|").replace("\n", " ")
        lines.append(
            f"| {label} | {stats['examples']} | {stats['default_accuracy']:.1%} | "
            f"{stats['raw_dump_accuracy']:.1%} | {stats['raw_overflow_rate']:.1%} | {stats['oracle_accuracy']:.1%} | "
            f"{stats['handoff_gap'] * 100:+.1f} pp | {stats['example_signal_yield']:.1%} | "
            f"{stats['agent_signal_yield']:.1%} |"
        )
    atomic_write(output_dir / "summary.md", "\n".join(lines) + "\n")
    return summary
