"""Paired screen gates and A/B tables from actual H3 request records."""

import csv
import json
import statistics as stats
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
METRICS = ["subject_consistency", "background_consistency", "musiq", "aesthetic", "laplacian_log_mean", "fft_high_energy_ratio", "raft_mean_flow_pixels", "raft_warp_rgb_mae", "integrated_lufs"]


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def csv_write(path, rows):
    if not rows:
        return
    with path.open("w") as handle:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()} for row in rows)


def dit(row):
    return max(sum(rank["profiles"]["Run Dit every step"]) for rank in row["ranks"])


def medians(source):
    result = {}
    for variant in source.iterdir():
        if not variant.is_dir():
            continue
        rows = [read(p) for p in (variant / "T01_P1").glob("*/metrics.json") if p.parent.name != "warmup"]
        if len(rows) != 3:
            continue
        result[variant.name] = dict(
            variant=variant.name,
            sp=rows[0]["sp"],
            window=rows[0]["window"],
            requests=3,
            request_s=stats.median(r["wall_s"] for r in rows),
            dit_s=stats.median(dit(r) for r in rows),
            non_dit_s=stats.median(r["wall_s"] - dit(r) for r in rows),
            rtf=stats.median(r["wall_s"] for r in rows) / (rows[0]["frames"] / rows[0]["fps"]),
            peak_gib_each_rank=[max(r["ranks"][k]["peak_gib"] for r in rows) for k in range(rows[0]["sp"])],
        )
        for field, label in {
            "text_s": "Run Text Encoder",
            "input_encoding_s": "Run Input Encoder",
            "video_vae_s": "Run Video VAE Decoder",
            "audio_vae_s": "Run Audio VAE Decoder",
            "encode_save_s": "Save Audio-Video Output",
            "dit_offload_s": "Offload DiT",
        }.items():
            result[variant.name][field] = stats.median(max(sum(rank["profiles"].get(label, [])) for rank in r["ranks"]) for r in rows)
    return result


def quality(source, anti, variant):
    rows = {}
    for path in (source / variant / "quality").glob("*/seed_*.json"):
        row = read(path)
        key = (row["id"], row["seed"])
        extra = anti / variant / key[0] / f"seed_{key[1]}.json"
        if extra.exists():
            row.update(read(extra))
        flow = source / variant / "flow" / key[0] / f"seed_{key[1]}" / "flow.json"
        if flow.exists():
            row.update(read(flow))
        rows[key] = row
    return rows


def main():
    definitions = read(HERE / "variants.json")
    timing = {}
    for name in ["B_timing", "B_timing_retry", "B_timing_extra", "B_screen"]:
        source = HERE / name
        if source.exists():
            timing.update(medians(source))
    for name in ["A_sp2_w4", "A_sp2_w4_retry"]:
        source = HERE / name
        resource = HERE / f"resources_{name}.json"
        cleanup = HERE / f"cleanup_{name}.json"
        if source.exists() and resource.exists() and cleanup.exists() and read(resource).get("resources_clear") and read(cleanup).get("task_returncode") == 0:
            rows = list(medians(source).values())
            write(HERE / "table1_A.json", rows)
            csv_write(HERE / "table1_A.csv", rows)
    write(HERE / "timing_B.json", timing)
    base = {(r["id"], r["seed"]): r for r in [read(p) for p in (WORK / "stage1/metrics").glob("*/seed_*.json")]}
    for key, row in base.items():
        row.update(read(WORK / "stage4/anti/HHHH" / key[0] / f"seed_{key[1]}.json"))
        row.update(read(WORK / "stage1/flow" / key[0] / f"seed_{key[1]}" / "flow.json"))
    legacy = {v: quality(WORK / "stage3/full_eval", WORK / "stage4/anti", v) for v in ["HHH", "HH"]}
    sigmas = {r["metric"]: r["pooled_within_prompt_seed_std"] for r in read(WORK / "stage1/noise_floor.json")["metrics"] + read(WORK / "stage4/anti_noise.json")}
    summaries = []
    samples = []
    for variant, definition in definitions.items():
        rows = quality(HERE / "B_eval", HERE / "B_eval/anti", variant)
        if len(rows) != 7 or variant not in timing:
            continue
        assert all(all(row.get(m) is not None for m in METRICS) for row in rows.values())
        delta = {m: stats.mean((row[m] - base[k][m]) / sigmas[m] for k, row in rows.items()) for m in METRICS}
        relative = {v: {m: stats.mean((row[m] - legacy[v][k][m]) / sigmas[m] for k, row in rows.items()) for m in METRICS} for v in legacy}
        lufs = stats.mean(abs(row["integrated_lufs"] - base[k]["integrated_lufs"]) / sigmas["integrated_lufs"] for k, row in rows.items())
        gates = {f"vsHH_{m}": relative["HH"][m] >= 0.5 for m in ["laplacian_log_mean", "fft_high_energy_ratio", "musiq"]}
        if variant.startswith("HLH050"):
            gates.update({f"vsHH_{m}": relative["HH"][m] >= -0.5 for m in ["subject_consistency", "background_consistency"]})
            gates["request_vsHH"] = timing[variant]["request_s"] <= 1.15 * timing["HH"]["request_s"]
        else:
            gates.update({f"vsHHH_{m}": relative["HHH"][m] >= -0.5 for m in ["subject_consistency", "background_consistency", "musiq", "aesthetic"]})
            gates["dit_vsHHH"] = timing[variant]["dit_s"] <= timing["HHH"]["dit_s"]
        gates["absolute_LUFS"] = lufs <= 0.5
        row = {
            **timing[variant],
            "bump": definition["cr_hlh_bump"],
            "n_pairs": 7,
            "delta_sigma_vsHHHH": delta,
            "delta_sigma_vsHHH": relative["HHH"],
            "delta_sigma_vsHH": relative["HH"],
            "lufs_abs_deviation_sigma": lufs,
            "gates": gates,
            "screen_pass": all(gates.values()),
        }
        summaries.append(row)
        for key, r in rows.items():
            samples.append(dict(variant=variant, id=key[0], seed=key[1], **{m: r[m] for m in METRICS}, **{m + "_delta_sigma": (r[m] - base[key][m]) / sigmas[m] for m in METRICS}))
    if summaries:
        write(HERE / "screen_summary.json", summaries)
        csv_write(HERE / "table2_B.csv", [{k: v for k, v in r.items() if k not in ["delta_sigma_vsHHHH", "delta_sigma_vsHHH", "delta_sigma_vsHH"]} | r["delta_sigma_vsHHHH"] for r in summaries])
        csv_write(HERE / "per_sample_sigma.csv", samples)
        write(HERE / "selection.json", dict(complete=len(summaries) == len(definitions), selected_for_full=[r["variant"] for r in summaries if r["screen_pass"]], n_completed=len(summaries)))
    print("SUMMARY", len(summaries), "screen variants; timing", list(timing))


if __name__ == "__main__":
    main()
