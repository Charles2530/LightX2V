"""Export actual bounded commands, exit states and delivered artifact counts."""

import json
import shlex
from pathlib import Path

S = Path(__file__).parent
records = []
for path in sorted(S.glob("task_*.json")):
    value = json.loads(path.read_text())
    records.append(
        {
            "record": str(path),
            "pid": value["pid"],
            "start_ticks": value["start_ticks"],
            "command": value["command"],
            "devices": value["devices"],
            "returncode": value.get("returncode"),
            "start": value["start"],
            "end": value.get("end"),
        }
    )
(S / "execution_records.json").write_text(json.dumps(records, indent=2) + "\n")
s = "# 本轮实际GPU命令与退出状态\n\n命令从项目根目录运行；单卡均CUDA_VISIBLE_DEVICES=0，独立MASTER_PORT避免重复初始化冲突。每批3500秒guard，正式请求前后边界检查，不声称连续独占。已停止、异常和无效消融不删除，也不纳入质量结论。\n\n"
for row in records:
    s += "## " + Path(row["record"]).name + "\n\n```bash\nCUDA_VISIBLE_DEVICES=0 " + shlex.join(row["command"]) + "\n```\n\n退出码：" + str(row["returncode"]) + "。\n\n"
(S / "COMMANDS.md").write_text(s)
print("Execution records", len(records))
