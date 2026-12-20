#!/usr/bin/env python3
"""Episode V: record using the exact episode IV/II voice profile, retain takes."""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

root=Path("videos/005-moderation")
manifest=json.loads((root/"production/manifest.json").read_text(encoding="utf-8"))
spec=importlib.util.spec_from_file_location("original_voice_pipeline", "automation/seneca04/produce.py")
pipeline=importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)
pipeline.ROWS=[(x["text"],[],x["role"]) for x in manifest["lines"]]
assert len(pipeline.ROWS)==15
part=int(sys.argv[1])
assert 0<=part<4
pipeline.record(part)
# Keep both unmodified candidates for a listening review, not just ASR selection.
dest=Path("voice-part")
takes=dest/"candidates"
takes.mkdir(exist_ok=True)
for i in range(part,len(pipeline.ROWS),4):
    for p in Path("output").glob(f"g{i:02d}v*"):
        if p.suffix in (".wav",".npy"):
            shutil.copy2(p,takes/p.name)
    assert (dest/f"g{i:02d}.wav").is_file()
print("Voice candidates saved. Proper-name stress and natural delivery require listening approval.")
