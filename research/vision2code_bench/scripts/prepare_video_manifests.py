"""Freeze official full video releases after downloads complete; retain missing media rows."""

import argparse
import json
from pathlib import Path

from settings import load

p = argparse.ArgumentParser()
p.add_argument("--config", type=Path, required=True)
a = p.parse_args()
D = load(a.config)["data_root"]


def write(root, rows):
    p = root / "full"
    p.mkdir(parents=True, exist_ok=True)
    (p / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (p / "ids.json").write_text(json.dumps([r["id"] for r in rows], indent=2) + "\n")
    return {
        "root": str(root),
        "count": len(rows),
        "input_ready": sum(r["input_ready"] for r in rows),
    }


def main():
    root = D / "video2code/animweb_bench_official"
    rows = []
    for i in range(1, 125):
        p = root / "raw/data" / str(i)
        video = p / "ground_truth.mp4"
        assert video.is_file()
        assets = {
            str(x.relative_to(p)): str(x.relative_to(D))
            for folder in ("assets", "stitched_assets")
            for x in (p / folder).rglob("*")
            if x.is_file()
        }
        assert not any("ground_truth" in name for name in assets)
        rows.append(
            {
                "id": str(i),
                "modality": "video",
                "output": "html",
                "inputs": {"target.mp4": str(video.relative_to(D))},
                "private_references": {
                    "ground_truth.html": str((p / "ground_truth.html").relative_to(D))
                },
                "allowed_assets": assets,
                "metadata": {"official_id": i, "source": "starry1001/AnimWeb-Bench"},
                "input_ready": True,
                "reference_ready": (p / "ground_truth.html").is_file(),
                "missing_inputs": [],
                "missing_references": [],
            }
        )
    receipts = [write(root, rows)]
    root = D / "video2code/compass_official_full"
    rows = []
    source = [
        json.loads(x)
        for x in (root / "raw/all/v2v/records.jsonl").read_text().splitlines()
    ]
    assert len(source) == 693
    for item in source:
        ident = item["task_id"]
        p = root / "materialized" / ident
        video = p / "target.mp4"
        ready = video.is_file()
        rows.append(
            {
                "id": ident,
                "modality": "video",
                "output": "html",
                "inputs": {
                    "target.mp4": str(video.relative_to(D)),
                    "prompt.txt": str((p / "prompt.txt").relative_to(D)),
                },
                "private_references": {
                    "official_record.json": str(
                        (p / "official_record.json").relative_to(D)
                    )
                },
                "allowed_assets": {},
                "metadata": {
                    "source": "code2video-compass/Code2Video-Compass",
                    "interval": [
                        item.get("keyclip_start_s"),
                        item.get("keyclip_end_s"),
                    ],
                    "reference_url": item.get("reference_url"),
                },
                "input_ready": ready,
                "reference_ready": True,
                "missing_inputs": [] if ready else ["target.mp4"],
                "missing_references": [],
            }
        )
    receipts.append(write(root, rows))
    (D / "video2code/video-data-ready.json").write_text(
        json.dumps(receipts, indent=2) + "\n"
    )
    print(receipts)


if __name__ == "__main__":
    main()
