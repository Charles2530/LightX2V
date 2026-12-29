"""Decode the original MP4 frames and mono waveform used by existing scores."""

import subprocess

import cv2
import numpy as np


def frames(path):
    video = cv2.VideoCapture(str(path))
    while True:
        ok, frame = video.read()
        if not ok:
            break
        yield frame
    video.release()


def audio(path):
    return np.frombuffer(subprocess.check_output(["ffmpeg", "-threads", "1", "-v", "error", "-i", str(path), "-ar", "48000", "-ac", "1", "-f", "f32le", "-"]), dtype="<f4")
