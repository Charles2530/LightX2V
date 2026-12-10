"""Scene-specific AV event diagnostics, not a validated semantic sync score.

Thresholds are fixed using only the reference-preparation clip. Visual events
are two skin components merging inside a fixed hand ROI, which can also mean
occlusion/deformation. Audio events are positive RMS-flux peaks, not a sound
classifier. Inspect the saved event frames before interpreting matches.
"""

import argparse
import csv
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import find_peaks

SETTINGS = {
    "analysis_size": [672, 384],
    "roi_xyxy": [160, 40, 520, 250],
    "skin_y_min": 50,
    "skin_cr_min": 140,
    "skin_cb_max": 135,
    "component_min_area": 150,
    "second_component_min_relative_area": 0.12,
    "min_total_mask_area": 700,
    "audio_rate": 32000,
    "rms_window_ms": 10,
    "rms_hop_ms": 5,
    "flux_relative_height": 0.15,
    "flux_relative_prominence": 0.10,
    "audio_min_distance_s": 0.20,
    "matching_window_s": 0.30,
    "visual_preceding_separate_frames": 2,
}


def match_events(visual, audio, window):
    # Monotonic one-to-one pairing: maximize matches, then minimize total lag.
    m, n = len(visual), len(audio)
    dp = [[(0, 0.0, []) for _ in range(n + 1)] for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            choices = [dp[i - 1][j], dp[i][j - 1]]
            lag = audio[j - 1] - visual[i - 1]
            if abs(lag) <= window:
                c, s, pairs = dp[i - 1][j - 1]
                choices.append((c + 1, s + abs(lag), pairs + [(i - 1, j - 1)]))
            dp[i][j] = max(choices, key=lambda x: (x[0], -x[1]))
    return dp[m][n][2]


def analyze(video, output):
    output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(video))
    assert cap.isOpened()
    fps = cap.get(cv2.CAP_PROP_FPS)
    traces = []
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, tuple(SETTINGS["analysis_size"]), interpolation=cv2.INTER_AREA)
        frames.append(small)
        x0, y0, x1, y1 = SETTINGS["roi_xyxy"]
        roi = small[y0:y1, x0:x1]
        ycc = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
        mask = ((ycc[:, :, 0] > 50) & (ycc[:, :, 1] > 140) & (ycc[:, :, 2] < 135)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        areas = sorted([int(s[cv2.CC_STAT_AREA]) for s in stats[1:] if s[cv2.CC_STAT_AREA] >= 150], reverse=True)
        total = int(np.count_nonzero(mask))
        state = -1
        if areas and total >= 700:
            state = 0 if len(areas) >= 2 and areas[1] >= 0.12 * areas[0] else 1
        traces.append(
            {
                "frame": len(frames) - 1,
                "time_s": (len(frames) - 1) / fps,
                "merge_proxy": state,
                "mask_area": total,
                "largest_area": areas[0] if areas else 0,
                "second_area": areas[1] if len(areas) > 1 else 0,
            }
        )
    cap.release()
    states = [r["merge_proxy"] for r in traces]
    event_indices = [i for i in range(2, len(states)) if states[i] == 1 and states[i - 1] == 0 and states[i - 2] == 0]
    visual = [i / fps for i in event_indices]
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(video), "-map", "0:a:0", "-ac", "1", "-ar", "32000", "-f", "f32le", "-"])
    audio = np.frombuffer(raw, dtype="<f4").astype(np.float64)
    assert np.isfinite(audio).all()
    sr = 32000
    window = 320
    hop = 160
    starts = np.arange(0, max(0, len(audio) - window + 1), hop)
    squares = np.concatenate(([0.0], np.cumsum(audio**2)))
    rms = np.sqrt((squares[starts + window] - squares[starts]) / window)
    times = (starts + window / 2) / sr
    flux = np.maximum(0, np.diff(rms, prepend=rms[0] if len(rms) else 0))
    if len(flux) and flux.max() > 1e-8:
        normalized = flux / flux.max()
        peaks, _ = find_peaks(normalized, height=0.15, prominence=0.10, distance=40)
    else:
        normalized = flux
        peaks = np.array([], dtype=int)
    sounds = [float(times[i]) for i in peaks]
    pairs = match_events(visual, sounds, 0.30)
    lags = [sounds[j] - visual[i] for i, j in pairs]
    result = {
        "video": str(video.resolve()),
        "settings": SETTINGS,
        "fps": fps,
        "frames": len(frames),
        "video_duration_s": len(frames) / fps,
        "audio_duration_s": len(audio) / sr,
        "visual_event_frames": event_indices,
        "visual_event_times_s": visual,
        "audio_event_times_s": sounds,
        "matches": [{"visual_index": i, "audio_index": j, "visual_s": visual[i], "audio_s": sounds[j], "audio_minus_video_ms": 1000 * (sounds[j] - visual[i])} for i, j in pairs],
        "unmatched_visual_indices": [i for i in range(len(visual)) if i not in {a for a, b in pairs}],
        "unmatched_audio_indices": [j for j in range(len(sounds)) if j not in {b for a, b in pairs}],
        "unknown_visual_frame_fraction": sum(s < 0 for s in states) / len(states),
        "median_signed_lag_ms": float(np.median(lags) * 1000) if lags else None,
        "median_abs_lag_ms": float(np.median(np.abs(lags)) * 1000) if lags else None,
        "warning": "Exploratory fixed-ROI skin-merge / audio-flux diagnostic. NOT ground truth, NOT a semantic AV sync benchmark. Merged hands, occlusion, motion blur, hallucinated anatomy or non-clap sounds can produce false events. No time offset was fitted or applied.",
        "sources": [
            "https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html",
            "https://docs.opencv.org/4.x/de/d25/imgproc_color_conversions.html",
            "https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.find_peaks.html",
        ],
    }
    (output / "events.json").write_text(json.dumps(result, indent=2) + "\n")
    with (output / "visual_trace.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(traces[0]))
        writer.writeheader()
        writer.writerows(traces)
    with (output / "audio_envelope.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "rms", "positive_flux_normalized"])
        writer.writerows(zip(times, rms, normalized))
    # Contact candidates plus +/-2 neighboring frames, for manual auditing.
    for page, begin in enumerate(range(0, len(event_indices), 6)):
        group = event_indices[begin : begin + 6]
        canvas = np.full((len(group) * 180, 5 * 280, 3), 245, dtype=np.uint8)
        for row, index in enumerate(group):
            for col, offset in enumerate(range(-2, 3)):
                k = max(0, min(len(frames) - 1, index + offset))
                frame = frames[k]
                crop = cv2.resize(frame[30:300, 140:540], (280, 180))
                cv2.putText(crop, f"f{k} / {k / fps:.3f}s", (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)
                if offset == 0:
                    cv2.rectangle(crop, (1, 1), (278, 178), (0, 0, 255), 3)
                canvas[row * 180 : (row + 1) * 180, col * 280 : (col + 1) * 280] = crop
        cv2.imwrite(str(output / f"visual_events_{page + 1}.jpg"), canvas)
    indices = np.linspace(0, len(frames) - 1, 12).astype(int)
    contact = np.zeros((3 * 192, 4 * 336, 3), np.uint8)
    for j, i in enumerate(indices):
        thumb = cv2.resize(frames[i], (336, 192))
        cv2.putText(thumb, f"f{i} / {i / fps:.2f}s", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        contact[(j // 4) * 192 : (j // 4 + 1) * 192, (j % 4) * 336 : (j % 4 + 1) * 336] = thumb
    cv2.imwrite(str(output / "overview.jpg"), contact)
    print(json.dumps({"video": str(video), "visual_candidates": len(visual), "audio_candidates": len(sounds), "pairs": len(pairs), "median_abs_lag_ms": result["median_abs_lag_ms"]}), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    analyze(args.video, args.output)
