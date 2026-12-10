"""Reference-pixel Laplacian texture strata, distinct from latent-coordinate variance proxy."""

import json
from pathlib import Path

import cv2
import numpy as np
from common import ITEMS, ROOT, SEEDS, SPLITS, WORK, csv_rows, region_masks


def main():
    rows = []
    source = list(__import__("csv").DictReader((WORK / "test_coverage.csv").open()))
    for scene in SPLITS["test"]:
        if not ITEMS[scene]["inputs"]:
            continue
        ref = Path(ITEMS[scene]["inputs"]["image_path"]["path"])
        ref = ref if ref.is_absolute() else ROOT / ref
        image = cv2.imread(str(ref))
        assert image is not None
        image = cv2.resize(image, (1344, 768), interpolation=cv2.INTER_LANCZOS4)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        patch = lap.reshape(24, 32, 42, 32)
        texture = patch.var((1, 3))
        for seed in SEEDS:
            import torch

            tr = torch.load(WORK / "trajectories" / scene / f"seed_{seed}/trajectory.pt", weights_only=True)
            shape = (tr["geometry"]["num_latent_frames"], 24, 42)
            bg = region_masks(scene, shape)["background"]
            tx = np.broadcast_to(texture, shape).reshape(-1)
            nonanchor = np.ones(shape, bool)
            nonanchor[0] = False
            if len(tr["condition"]) > 1008:
                nonanchor[-1] = False
            mask = bg & (tx >= np.quantile(tx[bg], 0.5)) & nonanchor.reshape(-1)
            ar = np.load(WORK / "analysis" / scene / f"seed_{seed}/k1.npz")
            vm = torch.load(WORK / "verifiers.pt", weights_only=False)[1]
            params = json.loads((WORK / "frozen_parameters.json").read_text())
            from candidates import predict

            for method in ["A0", "A1", "A2_same025", "A2_local025", "A3", "A4", "A5"]:
                vf = torch.from_numpy(ar[method + "_verifier"])
                score = vf[:, 4].numpy() if method == "A1" else predict(vf, vm[method]).flatten().numpy()
                err = ar[method + "_error"]
                for point, tol in enumerate(params["tolerances"]["1"]):
                    accepted = mask & (score <= params["thresholds"]["1"][method][point])
                    good = err <= tol
                    direct = ar["A0_error"] <= tol
                    rows.append(
                        dict(
                            scene=scene,
                            seed=seed,
                            point=point,
                            method=method,
                            region="reference_pixel_textured_background_nonanchor",
                            region_tokens=int(mask.sum()),
                            accepted=int(accepted.sum()),
                            accepted_fraction_full=float(accepted.sum() / len(bg)),
                            precision=float(good[accepted].mean()) if accepted.any() else None,
                            net_new_qualified_full=float(((good & ~direct & mask).sum() - (~good & direct & mask).sum()) / len(bg)),
                            texture_definition="source first-reference resized1344x768 native grayscale Laplacian variance32x32; background upper half; reference-observable; no semantic segmentation",
                        )
                    )
    csv_rows(WORK / "texture_coverage.csv", rows)
    print("TEXTURE_COVERAGE_DONE", len(rows), flush=True)


if __name__ == "__main__":
    main()
