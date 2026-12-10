import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
URL = "https://oi1te0vzc7x.feishu.cn/wiki/NBcpwFc30iAAnXkLw0vcd9Tqnxc?from=from_copylink"


def read(kind):
    args = ["read", "--blocks"] if kind == "blocks" else ["outline"]
    r = subprocess.run(["bash", "/root/initial/tools/feishu.sh", *args, "--document", URL], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr)
    data = json.loads(r.stdout)
    (HERE / ("blocks_after.json" if kind == "blocks" else "outline_after.json")).write_text(r.stdout)
    return data


with ThreadPoolExecutor(max_workers=2) as pool:
    blocks, outline = list(pool.map(read, ["blocks", "outline"]))

content = blocks["content"]
(HERE / "readback.txt").write_text(content)
remote = {x["block_id"]: x for x in blocks["blocks"]}
old_outline = json.loads((HERE / "outline_before.json").read_text())
old_ids = {x["block_id"] for x in old_outline["blocks"]}
now_ids = {x["block_id"] for x in outline["blocks"]}
checks = {
    "original_top_level_blocks_preserved": old_ids <= now_ids,
    "latest_summary_at_start": outline["blocks"][0]["text"].startswith("最新总览：方法选择实验汇总"),
    "raw_markdown_media_refs_absent": "![" not in content,
}
headings = [
    "补充实验总记录：轨迹、上下文与方法选择",
    "二、同一条四步轨迹中 token 是否逐步定型",
    "三、分支不确定度与上下文干预",
    "四、真实提交风险：低方差是否足以直接冻结",
    "五、Repair Commit：oracle 上限、简单预测器与轻量头",
    "六、自身历史与上下文：固定提交位置的公平对照",
    "七、第一步确认与后续引导：12 个 prompt 的留出闭环",
    "八、最新闭环的完整原声视频",
    "九、方法选择与下一步",
    "十一、复现与产物",
]
checks["all_sections_present_once"] = all(content.count(h) == 1 for h in headings)
checks["key_numbers_present"] = all(v in content for v in ["29.527", "23.622", "25.695", "0.0018", "55.5%", "18.5%", "5.96%", "1.149"])
media = {"videos": 0, "images": 0}
missing = []
parts = []
for receipt_file in sorted(HERE.glob("0*_receipt.json")):
    receipt = json.loads(receipt_file.read_text())
    if "state_file" not in receipt:
        continue
    state = json.loads(Path(receipt["state_file"]).read_text())
    relations = state["relations"]
    parts.append({"part": receipt_file.stem, "status": receipt["status"], "complete": state.get("complete", False)})
    for asset in state["converted"].get("block_id_to_image_urls", []):
        local = asset["block_id"]
        rid = relations.get(local)
        block = remote.get(rid, {})
        if block.get("block_type") == 27:
            media["images"] += 1
            if not block.get("image", {}).get("token"):
                missing.append({"part": receipt_file.stem, "block": rid, "type": "image"})
        elif block.get("block_type") == 33:
            media["videos"] += 1
            children = [remote.get(x, {}) for x in block.get("children", [])]
            if not any(x.get("block_type") == 23 and x.get("file", {}).get("token") for x in children):
                missing.append({"part": receipt_file.stem, "block": rid, "type": "video"})
        else:
            missing.append({"part": receipt_file.stem, "block": rid, "type": "unknown"})
checks["all_uploads_succeeded"] = len(parts) == 8 and all(x["status"] == "succeeded" and x["complete"] for x in parts)
checks["all_media_blocks_populated"] = not missing and media == {"videos": 69, "images": 20}
result = {
    "status": "passed" if all(checks.values()) else "failed",
    "revision_id": outline["revision_id"],
    "top_level_blocks": len(outline["blocks"]),
    "total_blocks": len(blocks["blocks"]),
    "media_added": media,
    "checks": checks,
    "missing_media": missing,
    "parts": parts,
}
(HERE / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
print(json.dumps(result, ensure_ascii=False))
raise SystemExit(0 if result["status"] == "passed" else 1)
