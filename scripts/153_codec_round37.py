#!/usr/bin/env python3
"""Exact codec bake-off over the retained R34 payload.

This is the honest test of the user's ZIP idea: the current artifact is already
zlib-compressed, so compare stronger built-in streams after reconstructing the
same Torch payload.  Only a >=20 MB exact win is retained for adapter charging.
"""
from __future__ import annotations

import json
from pathlib import Path

from eaimath.artifact import load_artifact, save_artifact
from eaimath.frontier35 import tree_hash
from eaimath.frontier37 import EVIDENCE, R34, ROOT, atomic_json, sha256


def main() -> None:
    root = ROOT / "codec"
    root.mkdir(parents=True, exist_ok=True)
    report_path = EVIDENCE / "codec.json"
    source_hash = sha256(R34)
    if report_path.exists():
        report = json.loads(report_path.read_text())
        if report["source_sha256"] != source_hash:
            raise ValueError("R34 changed after the codec contract was frozen")
        selected = report.get("selected_artifact")
        if selected and sha256(selected) != report["selected_sha256"]:
            raise ValueError("retained codec winner changed")
        print(json.dumps(report, indent=2))
        return
    payload = load_artifact(R34)
    reference_tree = tree_hash(payload)
    candidates = [
        ("zlib9", "zlib", {"zlib_level": 9}),
        ("lzma6", "lzma", {"lzma_preset": 6}),
        ("lzma9", "lzma", {"lzma_preset": 9}),
    ]
    rows = [{"name": "current_zlib6", "bytes": R34.stat().st_size, "sha256": source_hash}]
    outputs: list[Path] = []
    for name, codec, options in candidates:
        output = root / f"r34_{name}.ptz"
        if output.exists():
            try:
                reopened = load_artifact(output)
            except Exception:
                output.unlink(missing_ok=True)
                Path(str(output) + ".json").unlink(missing_ok=True)
        if not output.exists():
            save_artifact(payload, output, lossless_codec=codec, **options)
        reopened = load_artifact(output)
        if tree_hash(reopened) != reference_tree:
            raise ValueError(f"codec candidate is not an exact payload round trip: {name}")
        rows.append({"name": name, "bytes": output.stat().st_size, "sha256": sha256(output),
                     "saving_vs_current": R34.stat().st_size - output.stat().st_size})
        outputs.append(output)
    best = min(rows, key=lambda row: (row["bytes"], row["name"]))
    selected = None
    if best["name"] != "current_zlib6" and R34.stat().st_size - best["bytes"] >= 20_000_000:
        selected = root / "r34_best.ptz"
        source = root / f"r34_{best['name']}.ptz"
        source.replace(selected)
        source_sidecar = Path(str(source) + ".json")
        if source_sidecar.exists():
            source_sidecar.replace(Path(str(selected) + ".json"))
        best["path"] = str(selected)
        best["sha256"] = sha256(selected)
    # Delete non-winning multi-GB codec trials after their exact measurements.
    for output in outputs:
        if output.exists() and output != selected:
            output.unlink()
        sidecar = Path(str(output) + ".json")
        if sidecar.exists():
            sidecar.unlink()
    report = {
        "format": "eaimath-r37-codec-bakeoff-v1",
        "source": str(R34),
        "source_sha256": source_hash,
        "source_tree_hash": reference_tree,
        "candidates": rows,
        "minimum_promotion_saving": 20_000_000,
        "best": best,
        "selected_artifact": str(selected) if selected else None,
        "selected_sha256": sha256(selected) if selected else None,
        "interpretation": (
            "Lossless recoding only; it cannot change model outputs. A retained win is used "
            "only to increase the physical adapter budget."
        ),
    }
    atomic_json(report_path, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
