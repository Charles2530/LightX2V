"""Read-only source checksum and complete audio/video decoding verification."""

import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WORK = Path(__file__).resolve().parent
ROOT = Path("/mnt/afs_1/charles/codes/5090/LightX2V-main")


def check(path):
    r = subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-map", "0:v:0", "-map", "0:a:0", "-threads", "2", "-f", "null", "-"], capture_output=True, text=True)
    probe = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height,nb_frames,sample_rate:format=duration", "-of", "json", str(path)], text=True)
    return dict(path=str(path.relative_to(WORK)), returncode=r.returncode, stderr=r.stderr, probe=json.loads(probe))


def main():
    files = sorted(WORK.glob("*/**/*.mp4"))
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(check, files))
    original = json.loads((WORK / "repository_readonly_manifest.json").read_text())
    changed = [name for name, h in original.items() if not (ROOT / name).is_file() or hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != h]
    result = dict(videos=rows, count=len(rows), decode_pass=all(r["returncode"] == 0 and not r["stderr"] for r in rows), changed_tracked_files=changed)
    (WORK / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print({k: v for k, v in result.items() if k != "videos"})
    assert result["decode_pass"] and not changed


if __name__ == "__main__":
    main()
