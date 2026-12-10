import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
URL = "https://oi1te0vzc7x.feishu.cn/wiki/NBcpwFc30iAAnXkLw0vcd9Tqnxc?from=from_copylink"
order = sorted(HERE.glob("0[1-6]_*.md")) + [HERE / "00_latest_summary.md"]
for source in order:
    receipt = HERE / (source.stem + "_receipt.json")
    if receipt.exists():
        try:
            if json.loads(receipt.read_text()).get("status") == "succeeded":
                print("ALREADY_UPLOADED", source.name, flush=True)
                continue
        except (ValueError, OSError):
            pass
    print(datetime.now(timezone.utc).isoformat(), "UPLOADING", source.name, flush=True)
    cmd = ["bash", "/root/initial/tools/feishu.sh", "upload", str(source), "--document", URL, "--state-dir", str(HERE / "upload_state")]
    if source.name.startswith("00_"):
        cmd.extend(["--index", "0"])
    result = subprocess.run(cmd, text=True, capture_output=True)
    (HERE / (source.stem + "_receipt.json")).write_text(result.stdout)
    (HERE / (source.stem + "_stderr.log")).write_text(result.stderr)
    if result.returncode:
        print("FAILED", source.name, "exit", result.returncode, flush=True)
        print(result.stderr[-3000:], flush=True)
        sys.exit(result.returncode)
    parsed = json.loads(result.stdout)
    print(json.dumps({"part": source.name, **{k: v for k, v in parsed.items() if k not in ["blocks", "block_ids", "state"]}}, ensure_ascii=False), flush=True)
print("ALL_UPLOADS_FINISHED", flush=True)
