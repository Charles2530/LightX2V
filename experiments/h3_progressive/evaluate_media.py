"""Decode AV, record structural audio diagnostics and single-frame I2AV fidelity."""

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.resolve()
results = []
reference = cv2.imread("/mnt/afs_1/charles/experiments/minimax_h3/official_prompts_20261101/sources/ramen_first.png")
for case in ["P1", "P1_confirm", "P2", "P5", "P1_sp2", "FL2AV", "P2_ablation_confirm"]:
    for metrics in sorted((ROOT / case).glob("*/metrics.json")):
        path = metrics.parent / "measured_0.mp4"
        probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,codec_type,width,height,nb_frames,duration", "-of", "json", str(path)]))
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        pcm = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-ar", "32000", "-ac", "2", "-f", "f32le", "-"])
        audio = np.frombuffer(pcm, dtype=np.float32).reshape(-1, 2)
        rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
        stats = {
            "case": case,
            "variant": metrics.parent.name,
            "video": str(path),
            "streams": probe["streams"],
            "full_decode_pass": True,
            "audio_rms": rms,
            "audio_rms_dbfs": float(20 * np.log10(max(rms, 1e-12))),
            "audio_peak": float(np.abs(audio).max()),
            "near_full_scale_fraction": float(np.mean(np.abs(audio) >= 0.99)),
            "notes": "Structural diagnostics only, not intelligibility, quality or AV synchronization.",
        }
        if case == "P5":
            cap = cv2.VideoCapture(str(path))
            ok, frame = cap.read()
            cap.release()
            if not ok:
                raise RuntimeError(path)
            target = cv2.resize(reference, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LANCZOS4)
            mse = np.mean((frame.astype(np.float64) - target.astype(np.float64)) ** 2)
            stats["first_frame_reference_psnr_db"] = float(10 * np.log10(255**2 / max(mse, 1e-12)))
        results.append(stats)
        (ROOT / "media_diagnostics.json").write_text(json.dumps(results, indent=2) + "\n")
        print(case, metrics.parent.name, "decode PASS", "rms dBFS", round(stats["audio_rms_dbfs"], 2), "first frame PSNR", stats.get("first_frame_reference_psnr_db"), flush=True)
