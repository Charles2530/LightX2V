"""Offline HTML privacy/schema and syntax checks, without inventing human GSB."""

import json
import re
import subprocess
from pathlib import Path

S = Path(__file__).parent
rows = []
for folder in sorted((S / "review").glob("priority_*")):
    html = (folder / "index.html").read_text()
    identity = json.loads((folder / "review_identity.json").read_text())
    assert identity["n_pairs"] == 48 and identity["gsb_filled"] is False
    for secret in ["LLHH", "HHHH", "BUMP010", "T01_P1", "F01_CLAP", "candidate", "reference", "blind_key.csv"]:
        assert secret not in html, secret
    script = re.search(r"<script>(.*?)</script>", html, re.S).group(1)
    data = json.loads(re.search(r"const DATA=(.*?);const FIELDS=", script).group(1))
    assert len(data["pairs"]) == 48
    for pair in data["pairs"]:
        assert (folder / pair["a"]).is_file() and (folder / pair["b"]).is_file()
    js = S / (folder.name + "_syntax.js")
    js.write_text(script)
    subprocess.run(["node", "--check", str(js)], check=True)
    js.unlink()
    assert all(f'name="{key}"' in html for key in ["quality", "audio", "sync"])
    rows.append(
        {
            "review": folder.name,
            "n_pairs": 48,
            "anonymous_relative_media_paths": True,
            "no_config_prompt_identity_in_html": True,
            "javascript_syntax_pass": True,
            "manual_browser_visual_check": False,
            "human_scores": 0,
        }
    )
(S / "review_validation.json").write_text(json.dumps(rows, indent=2) + "\n")
print("HTML_VALIDATED", rows)
