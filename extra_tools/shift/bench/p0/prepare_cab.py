"""Download one pinned upstream implementation for the optional CAB comparison."""

import hashlib
import os
from pathlib import Path
from urllib.request import urlopen

from cab import COMMIT, SHA256

target = Path(os.environ["R"]) / "sources/scheduling_cab.py"
target.parent.mkdir(parents=True, exist_ok=True)
if not target.exists():
    data = urlopen(f"https://raw.githubusercontent.com/Anuska-Roy/CAB/{COMMIT}/scheduling_cab.py", timeout=45).read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise RuntimeError("Upstream CAB checksum mismatch")
    target.write_bytes(data)
assert hashlib.sha256(target.read_bytes()).hexdigest() == SHA256
print("CAB source pinned and verified", COMMIT)
