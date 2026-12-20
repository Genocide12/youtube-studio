#!/usr/bin/env python3
"""Episode VI: original author profile, complete takes, no word splicing."""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

root = Path("videos/006-self-friendship")
manifest = json.loads((root / "production/manifest.json").read_text(encoding="utf-8"))
spec = importlib.util.spec_from_file_location("series_voice", "automation/seneca04/produce.py")
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)
pipeline.ROWS = [(row["text"], [], row["role"]) for row in manifest["lines"]]
assert len(pipeline.ROWS) == 15
part = int(sys.argv[1])
assert 0 <= part < 4
pipeline.record(part)
dest = Path("voice-part")
takes = dest / "candidates"
takes.mkdir(exist_ok=True)
for i in range(part, len(pipeline.ROWS), 4):
    assert (dest / f"g{i:02d}.wav").stat().st_size > 1000
    for p in Path("output").glob(f"g{i:02d}v*"):
        if p.suffix in (".wav", ".npy"):
            shutil.copy2(p, takes / p.name)
print("Whole-phrase candidates recorded; manual listening still required.")
