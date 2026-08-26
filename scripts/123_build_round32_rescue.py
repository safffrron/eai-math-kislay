#!/usr/bin/env python3
"""Build an outcome-routed student/teacher trajectory mixture for Round 32."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def load(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            key = str(row["example_id"])
            if key in rows:
                raise SystemExit(f"duplicate example id in {path}: {key}")
            rows[key] = row
    return rows


def main() -> None:
    args = arguments()
    if args.out.exists() or args.report.exists():
        raise SystemExit("refusing to overwrite frozen Round-32 rescue mixture")
    student = load(args.student)
    teacher = load(args.teacher)
    if set(student) != set(teacher):
        raise SystemExit(
            f"student/teacher id mismatch: {len(student)} versus {len(teacher)}"
        )

    selected_teacher = 0
    student_correct = 0
    teacher_correct = 0
    unresolved = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as handle:
        for key in student:
            student_row = student[key]
            teacher_row = teacher[key]
            student_ok = bool(student_row.get("correct"))
            teacher_ok = bool(teacher_row.get("correct"))
            student_correct += int(student_ok)
            teacher_correct += int(teacher_ok)
            use_teacher = not student_ok and teacher_ok
            selected_teacher += int(use_teacher)
            unresolved += int(not student_ok and not teacher_ok)
            chosen = dict(teacher_row if use_teacher else student_row)
            chosen["r32_trajectory_source"] = "teacher_rescue" if use_teacher else "student"
            chosen["r32_student_correct"] = student_ok
            chosen["r32_teacher_correct"] = teacher_ok
            handle.write(json.dumps(chosen, ensure_ascii=False) + "\n")

    report = {
        "format": "eaimath-round32-rescue-mixture-v1",
        "records": len(student),
        "student_correct": student_correct,
        "teacher_correct": teacher_correct,
        "teacher_rescues": selected_teacher,
        "unresolved": unresolved,
        "teacher_rescue_rate": selected_teacher / max(len(student), 1),
        "mixture_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
