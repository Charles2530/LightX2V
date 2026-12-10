"""Low-overhead GPU clocks/utilization and phase progress; no process command strings."""

import json
import os
import subprocess
import time

from common import WORK

parent = int(os.environ.get("EXPERIMENT_PIPELINE_PID", "2720344"))
with (WORK / "resource_monitor.jsonl").open("a", buffering=1) as f:
    while True:
        try:
            os.kill(parent, 0)
        except ProcessLookupError:
            break
        g = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=timestamp,index,uuid,name,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu,memory.used", "--format=csv,noheader"], text=True
        )
        p = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader"], text=True)
        f.write(json.dumps(dict(utc=time.time(), gpu=g, processes=p)) + "\n")
        time.sleep(40)
