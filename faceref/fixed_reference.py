"""Materialize the one content-addressed source PNG once in this serving session."""
import hashlib
import json
import os
import time
from pathlib import Path
from bus import RUN, requests, done
from reference import main as encode

root = Path(os.environ["SOL_ROOT"])
info = None
for i, req, case, index in requests("fixed_reference"):
    png = Path(case["first_frame"])
    expected_png = Path(os.environ.get("DEMO_IMAGE", root/"inputs/demo-girl.png"))
    assert png.samefile(case["last_frame"]) and png.samefile(expected_png)
    key = json.loads((req/"entry.json").read_text())["png_sha256"]
    hit = info is not None
    if not hit:
        import sys
        sys.argv = [sys.argv[0], str(root), str(RUN/"fixed-reference"/key), str(png)]
        encode()
        info=json.loads((RUN/"fixed-reference"/key/"reference.json").read_text())
    assert info["png_sha256"] == key
    done("fixed_reference",i,cache_hit=hit,encoder_calls=1,**info)
