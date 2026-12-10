"""Sequential continuation, fresh controls and validated routing experiments."""

import copy
import fcntl
import json
import subprocess
import time

from run_h3_consistent_study import environment
from run_h3_frontier_study import BASE_CONFIG, EXP, INPUTS, PYTHON, ROOT, read


def main():
    lock = (EXP / "followup.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    while not (EXP / "done.json").exists():
        time.sleep(10)
    env = environment()
    env["MASTER_PORT"] = "29615"
    bench = EXP / "router_microbench.json"
    if not bench.exists():
        with (EXP / "router_microbench.log").open("w") as log:
            p = subprocess.run([PYTHON, "-u", str(ROOT / "bench_h3_frontier_router.py")], env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        assert p.returncode == 0, "microbench failed; inspect preserved log"
    assert read(bench)["status"] == "complete"
    base = read(BASE_CONFIG)
    cases = [
        ("control90", {}, 3, "本轮固定 90%，同输入同权重，3 次"),
        ("control95", {"dynamic_sparse_attn_setting": {"sparsity_ratio": 0.95, "operator": "sage2"}}, 1, "本轮固定 95% 对照"),
        ("direct90", {"research_frontier_router": {"mode": "direct"}}, 3, "直接 top-k 索引表；选块、次序与基线逐位一致"),
        ("reuse_guarded90", {"research_frontier_router": {"mode": "reuse_guarded", "threshold": 0.15}}, 1, "第 2/3 步采样 QK 相对变化 < 0.15 时复用；首末步重算"),
        ("reuse_forced90", {"research_frontier_router": {"mode": "reuse_forced"}}, 1, "第 2/3 步强制复用首步每层路由；首末步重算，质量风险对照"),
        ("rule90_95", {"research_frontier_router": {"mode": "rule", "threshold": 0.15}}, 1, "本地规则：第 2/3 步 QK 变化 < 0.15 用 95%，否则 90%；非 JEV 模型"),
    ]
    summary = read(EXP / "followup_summary.json", [])
    (EXP / "followup_plan.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2) + "\n")
    for name, changes, repeats, note in cases:
        if any(x["name"] == name for x in summary):
            continue
        cfg = copy.deepcopy(base)
        cfg.update(changes)
        path = EXP / "configs" / f"{name}.json"
        path.write_text(json.dumps(cfg, indent=2) + "\n")
        out = EXP / "runs" / name
        assert not out.exists(), f"Preserving existing partial run: {out}"
        cmd = [
            PYTHON,
            "-u",
            str(ROOT / "run_h3_inference_ablation.py"),
            "--config",
            str(path),
            "--label",
            name,
            "--output-dir",
            str(out),
            "--repeats",
            str(repeats),
            "--seed",
            "42",
            "--prompt-file",
            str(INPUTS / "prompt.txt"),
            "--first-frame",
            str(INPUTS / "first_frame.png"),
            "--last-frame",
            str(INPUTS / "last_frame.png"),
        ]
        print("BEGIN " + name, flush=True)
        start = time.time()
        with (EXP / (name + ".log")).open("w") as log:
            p = subprocess.run(cmd, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        m = read(out / "metrics.json", {})
        row = {"name": name, "note": note, "status": m.get("status", "failed_before_metrics"), "exit_code": p.returncode, "process_wall_s": time.time() - start, "error": m.get("error")}
        summary.append(row)
        (EXP / "followup_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        print("END " + json.dumps(row, ensure_ascii=False), flush=True)
        if p.returncode:
            raise RuntimeError(row)
    (EXP / "followup_done.json").write_text(json.dumps({"status": "complete", "cases": len(summary)}) + "\n")


if __name__ == "__main__":
    main()
