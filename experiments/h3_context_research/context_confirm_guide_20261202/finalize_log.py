"""Index all complete stage logs without authentication/environment dumps."""

from common import WORK

with (WORK / "run.log").open("w") as out:
    for p in sorted(WORK.glob("*.log")):
        if p.name == "run.log":
            continue
        out.write("\n\n===== " + p.name + " =====\n")
        out.write(p.read_text(errors="replace"))
print("COMBINED_LOG_READY")
