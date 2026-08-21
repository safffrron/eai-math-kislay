"""Regression tests for the course-mandated root-level ``code.py`` files."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "submission",
    (
        "week01_track1_20",
        "week01_track1_40",
        "week02_track1_20",
        "week02_track1_40",
    ),
)
def test_required_code_module_does_not_shadow_stdlib(submission: str) -> None:
    """PyTorch's ``pdb`` import must still see the stdlib code API."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import code; "
                "assert hasattr(code, 'InteractiveConsole'); "
                "from code import convert_from_hf_checkpoint, convert_to_hf_checkpoint; "
                "assert callable(convert_from_hf_checkpoint); "
                "assert callable(convert_to_hf_checkpoint)"
            ),
        ],
        cwd=ROOT / "submissions" / submission,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
