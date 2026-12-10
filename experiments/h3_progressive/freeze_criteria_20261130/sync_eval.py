"""CPU reference SyncNet embeddings with S3FD-tracked full-clip face crops."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import medfilt

WORK = Path(__file__).resolve().parent
REFERENCE = WORK / "syncnet/syncnet_python-master"
sys.path.insert(0, str(REFERENCE))
import python_speech_features
from SyncNetInstance import calc_pdist
from SyncNetModel import S
from detectors import S3FD


def evaluate(path, detector, model):
    dst = path.parent / "syncnet"
    dst.mkdir(exist_ok=True)
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-vf", "fps=25,scale=672:384", "-threads", "2", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"])
    frames = np.frombuffer(raw, np.uint8).reshape(-1, 384, 672, 3)
    detections = []
    for index in range(0, len(frames), 5):
        boxes = detector.detect_faces(cv2.cvtColor(frames[index], cv2.COLOR_BGR2RGB), conf_th=0.9, scales=[1.0])
        if len(boxes):
            # One speaking face; use the largest confident face in the shot.
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            detections.append((index, *boxes[np.argmax(areas), :4]))
    assert len(detections) >= 3, (path, len(detections))
    detections = np.array(detections)
    box = np.stack([np.interp(np.arange(len(frames)), detections[:, 0], detections[:, i]) for i in range(1, 5)], axis=1)
    size = medfilt(np.maximum(box[:, 2] - box[:, 0], box[:, 3] - box[:, 1]) / 2, 13)
    cx = medfilt((box[:, 0] + box[:, 2]) / 2, 13)
    cy = medfilt((box[:, 1] + box[:, 3]) / 2, 13)
    cropped = []
    for image, bs, x, y in zip(frames, size, cx, cy):
        padding = int(bs * 1.8)
        image = np.pad(image, ((padding, padding), (padding, padding), (0, 0)), constant_values=110)
        my, mx = y + padding, x + padding
        face = image[int(my - bs) : int(my + bs * 1.8), int(mx - bs * 1.4) : int(mx + bs * 1.4)]
        cropped.append(cv2.resize(face, (224, 224)))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst / "audio.wav")], check=True)
    rate, audio = wavfile.read(dst / "audio.wav")
    mfcc = python_speech_features.mfcc(audio, rate).T
    image_tensor = torch.from_numpy(np.stack(cropped)).permute(3, 0, 1, 2)[None].float()
    audio_tensor = torch.from_numpy(mfcc.copy())[None, None].float()
    length = min(len(cropped), len(audio) // 640)
    visual, acoustic = [], []
    for start in range(0, length - 5, 16):
        indices = range(start, min(length - 5, start + 16))
        visual.append(model.forward_lip(torch.cat([image_tensor[:, :, i : i + 5] for i in indices])).cpu())
        acoustic.append(model.forward_aud(torch.cat([audio_tensor[:, :, :, i * 4 : i * 4 + 20] for i in indices])).cpu())
    visual, acoustic = torch.cat(visual), torch.cat(acoustic)
    distances = torch.stack(calc_pdist(visual, acoustic, vshift=15), dim=1)
    mean_distance = distances.mean(dim=1)
    minimum, argmin = mean_distance.min(dim=0)
    confidence = mean_distance.median() - minimum
    row = {
        "sync_c": float(confidence),
        "sync_d": float(minimum),
        "offset_25fps": int(15 - argmin),
        "frames_25fps": len(frames),
        "original_video": str(path),
        "face_detection_stride": 5,
        "interpolated_detections": len(detections),
        "crop_scale": 0.4,
        "audio_hz": 16000,
        "shift_search_frames": 15,
        "model": "joonson/syncnet_python syncnet_v2",
        "device": "cpu",
        "preprocessing": "whole-clip 25fps, S3FD per5frames at 672x384, single largest face, interpolated boxes, median13, reference asymmetric224 crop; BGR 0-255 input",
    }
    np.savez_compressed(
        dst / "raw_scores.npz", mean_distance=mean_distance.numpy(), visual_embeddings=visual.numpy(), audio_embeddings=acoustic.numpy(), detected_boxes=detections, interpolated_boxes=box
    )
    cv2.imwrite(str(dst / "middle_face.jpg"), cropped[len(cropped) // 2])
    (path.parent / "sync.json").write_text(json.dumps(row, indent=2) + "\n")
    print("SYNC_DONE", path.parent.name, json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.set_grad_enabled(False)
    cv2.setNumThreads(2)
    os.chdir(REFERENCE)
    detector = S3FD(device="cpu")
    model = S(num_layers_in_fc_layers=1024)
    model.load_state_dict(torch.load(REFERENCE / "data/syncnet_v2.model", map_location="cpu", weights_only=True))
    model.eval()
    while True:
        paths = sorted((WORK / "online/I02_FACE").glob("*/timing.json"))
        for timing in paths:
            if not (timing.parent / "sync.json").exists():
                evaluate(timing.parent / "video.mp4", detector, model)
        if not args.watch or len(paths) >= 11:
            break
        time.sleep(20)


if __name__ == "__main__":
    main()
