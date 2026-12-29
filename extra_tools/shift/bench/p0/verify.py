"""Audit actual DiT step logs, paired metrics, reused baselines and critical weights."""

import json
import re

import numpy as np
import torch
from data import budgets, metadata, previous, pure, read, root, save
from solver import coefficients

torch.set_num_threads(1)


def log_counts():
    found = {}
    for stem in ("pilot0", "phase10", "phase11", "phase20", "phase21"):
        p = root / "logs" / stem
        assert p.with_suffix(".out").read_text().strip().endswith("exit=0")
        track = []
        for line in p.with_suffix(".log").read_text().splitlines():
            match = re.search(r"==> MiniMax-H3 step: (\d+) / (\d+)", line)
            if match:
                track.append(tuple(map(int, match.groups())))
            if line.startswith("DONE "):
                key = line.split()[1]
                n = len(track)
                assert track == [(i + 1, n) for i in range(n)] and n > 0
                assert key not in found
                found[key] = n
                track = []
        assert not track
    records = [r for p in root.glob("run?.jsonl") for r in map(json.loads, p.open())]
    assert len(records) == len({r["key"] for r in records}) == 448
    assert found == {r["trajectory"]: r["nfe"] for r in records}
    assert len(found) == 384 and sum(found.values()) == 3264
    assert all(r["branch_nfe"] == 0 for r in records)
    save("trajectories.csv", [dict(key=k, nfe=n) for k, n in found.items()])
    for r in records:
        if r["method"] != "Last":
            continue
        other = r["key"].replace("_Last", "_PhysLast")
        a = torch.load(root / f"latent/{r['key']}.pt", map_location="cpu", weights_only=True)
        b = torch.load(root / f"latent/{other}.pt", map_location="cpu", weights_only=True)
        assert torch.equal(a[1], b[1])
        assert not torch.equal(a[0], b[0])
    print("PASS main trajectories", len(found), "actual DiT", sum(found.values()), "endpoints", len(records))


def statistics():
    meta = metadata()
    data = read(root / "samples.csv")
    assert len(data) == len({r["key"] for r in data}) == 672
    old = {r["key"]: r for f in (previous, pure) for r in read(f / "samples.csv") if r["cohort"] == "main"}
    for row in data:
        if row["key"] in old:
            for k in ("G", "video_mse", "audio_mse", "edge", "abs_log_edge", "clip", "clap", "v_d2", "a_d2", "sync_gap"):
                assert float(row[k]) == float(old[row["key"]][k]), (row["key"], k)
        folder, rec = meta[int(row["seed"]), int(row["steps"]), row["method"]]
        assert row["source_key"] == rec["key"]
        g = np.sqrt(float(row["video_mse"]) * float(row["audio_mse"]))
        np.testing.assert_allclose(g, float(row["G"]), rtol=1e-12)
        np.testing.assert_allclose(float(row["video_low"]) + float(row["video_high"]), float(row["video_mse"]), atol=1e-14)
    idx = np.random.default_rng(722001).integers(16, size=(20000, 16))
    for n in budgets:

        def g(method):
            rows = sorted([r for r in data if int(r["steps"]) == n and r["method"] == method], key=lambda r: r["seed"])
            assert len(rows) == 16
            return np.array([float(r["G"]) for r in rows])

        for b in ("A2", "PhysLast", "W", "CAB"):
            e = next(r for r in read(root / "paired.csv") if int(r["steps"]) == n and r["vs"] == b and r["metric"] == "G")
            z = g("Last") / g(b)
            t = np.log(np.prod(z[idx], axis=1)) / 16
            lo, hi = 100 * np.expm1(np.quantile(t, [0.025, 0.975]))
            np.testing.assert_allclose([lo, hi], [float(e["lo"]), float(e["hi"])], atol=1e-10)
            assert sum(z < 1) == int(e["wins"])
    print("PASS reused baseline scores, MSE, band identity, paired intervals and wins")


def weights():
    rows = []
    all_meta = metadata()
    for n in budgets:
        for channel, b in (("video", 12.0), ("audio", 3.0)):
            arr = all_meta[722001, n, "Last"][1]["sigma"][0 if channel == "video" else 1]
            cfg = coefficients(arr, b, "Last")
            for k in range(1, n):
                w, beta = cfg[k]
                s = max(1.0, b / (n - 1)) if k == n - 1 else b
                q, now, nxt = arr[k - 1 : k + 2]

                def u(t):
                    return t / (s - (s - 1) * t)

                ref = (u(now) - u(nxt)) / (2 * (u(q) - u(now)))
                np.testing.assert_allclose(w, ref, rtol=1e-12)
                assert 0 <= beta and w <= 1.5 - 2 / n + 2e-6
                rows.append(dict(steps=n, modality=channel, k=k, sigma=now, gauge=s, weight=w, beta=beta, cap_active=int(b > n - 1), physical_last=0.5 + (b - 1) / n))
    save("weights.csv", rows)
    print("PASS all actual weights and activation flags")


if __name__ == "__main__":
    log_counts()
    statistics()
    weights()
