"""Additional per-token adjacent distances and configuration provenance."""

import platform

import cv2
import numpy as np
import scipy
import torch
from common import SCENES, WORK, write


def main():
    for scene in SCENES:
        f = WORK / "data" / scene
        drafts = np.load(f / "drafts_raw.npy").astype(float)
        den = float(np.load(f / "k1.npz")["denominator"])
        a, b = drafts[1:3]
        delta = b - a
        np.savez_compressed(
            f / "d23_distances.npz",
            L1_raw=abs(delta).mean(1),
            L2_raw=np.linalg.norm(delta, axis=1),
            L1=abs(delta).mean(1) / np.sqrt(den),
            L2=np.linalg.norm(delta, axis=1) / np.sqrt(den),
            cosine_distance=1 - (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-15),
        )
    write(
        WORK / "config_snapshot/dependencies_cpu.json",
        {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "opencv": cv2.__version__,
        },
    )
    print("ENRICH_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
