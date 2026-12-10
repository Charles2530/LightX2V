"""Audit, native freeze replay, capacity-matched LOSO residual fits and held-out scores."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from common import ROOT, SCENES, SOURCE, WORK, csv_rows, region_masks, write
from features import PROJ, features, fit, predict, risk_features

sys.path.insert(0, str(ROOT))
from lightx2v.models.schedulers.minimax_h3.token_saturation import MiniMaxH3TokenSaturationScheduler as Native

PRIOR = Path("/mnt/afs_1/charles/experiments/context_repair_decision_20261201")
torch.set_num_threads(8)


def native(d, shape):
    obj = object.__new__(Native)
    obj.grid_shape = shape
    obj.temporal_sigma = obj.spatial_sigma = 1.0
    obj.bucket = 1024
    obj.max_ratio = 0.6
    obj.frozen = torch.zeros(len(d[0]), dtype=torch.bool)
    committed = torch.zeros_like(d[0])
    masks = {}
    steps = torch.full((len(d[0]),), 4)
    for k in [2, 3]:
        active = ~obj.frozen
        scale = torch.where(obj.frozen, committed.norm(dim=1), d[k - 1].norm(dim=1)).median().clamp_min(1e-6)
        score = (d[k - 1] - d[k - 2]).norm(dim=1) / scale
        smooth = obj._masked_smooth(score, active)
        chosen, _ = obj._choose(smooth, active, 0.2, int(obj.frozen.sum()))
        obj.frozen[chosen] = True
        committed[chosen] = d[k - 1, chosen]
        steps[chosen] = k
        masks[k] = ~obj.frozen.clone()
    return masks, steps


def audit():
    old = {r["path"]: r for r in json.loads((PRIOR.parent / "contextual_repair_20261201/source_files.json").read_text())}
    rows = []
    mapping = []
    for scene in SCENES:
        folder = WORK / "data" / scene
        folder.mkdir(parents=True, exist_ok=True)
        dense = torch.load(SOURCE / scene / "dense_drafts.pt", weights_only=True, map_location="cpu")
        geo = dense["geometry"]
        cv = geo["num_condition_video_rows"]
        shape = (geo["num_latent_frames"], 24, 42)
        assert [s["step"] for s in dense["snapshots"]] == [1, 2, 3, 4]
        drafts = torch.stack([s["video"][cv:] for s in dense["snapshots"]])
        masks, steps = native(drafts, shape)
        for file in [SOURCE / scene / "dense_drafts.pt"] + sorted((SOURCE / scene).glob("full_k*_b*.pt")):
            h = hashlib.sha256()
            with file.open("rb") as f:
                for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                    h.update(chunk)
            digest = h.hexdigest()
            assert digest == old[str(file)]["sha256"]
            rows.append({"path": str(file), "sha256": digest, "bytes": file.stat().st_size})
        assert len(list((SOURCE / scene).glob("full_k*_b*.pt"))) == 24
        for name in ["geometry.json", "request.json", "condition_rows.npy", "dense_audio.npz"]:
            shutil.copy2(PRIOR / "data" / scene / name, folder / name)
        np.save(folder / "drafts_raw.npy", drafts.numpy())
        torch.save({"remaining": masks, "freeze_at": steps}, folder / "native_masks.pt")
        for k in [2, 3]:
            y = []
            for b in range(8):
                value = torch.load(SOURCE / scene / f"full_k{k}_b{b}.pt", weights_only=True, map_location="cpu")
                assert value["k"] == k and value["branch"] == b
                assert value["video"].shape == dense["snapshots"][0]["video"].shape
                assert torch.equal(value["video"][:cv], dense["snapshots"][0]["video"][:cv])
                y.append(value["video"][cv:])
            y = torch.stack(y).double()
            mu = y.mean(0)
            v = (y - mu).square().sum(2).mean(0)
            halves = torch.stack((y[:4].mean(0), y[4:].mean(0)))
            hvar = torch.stack(((y[:4] - halves[0]).square().sum(2).mean(0), (y[4:] - halves[1]).square().sum(2).mean(0)))
            den = drafts[3].double().norm(dim=1).median().square().item()
            np.savez(folder / f"target_k{k}.npz", mu=mu.float().numpy(), halves=halves.float().numpy(), half_var=hvar.float().numpy(), V=v.float().numpy(), den=den)
        mapping.append(
            {
                "scene": scene,
                "shape": list(drafts.shape),
                "dtype": str(drafts.dtype),
                "grid": shape,
                "branches": 24,
                "remaining_after2": int(masks[2].sum()),
                "remaining_after3": int(masks[3].sum()),
                "sigma": [s["sigma_video"] for s in dense["snapshots"]],
                "step_mapping": "snapshot index=k-1; actual forwards1..4; branch k=fork after actual forward k",
                "token_mapping": "t=i//1008,y=i%1008//42,x=i%42; exclude condition prefix",
                "native_freeze_counts": {str(k): int((steps == k).sum()) for k in [2, 3]},
            }
        )
        print("AUDIT", mapping[-1], flush=True)
    out = WORK / "config_snapshot"
    out.mkdir(exist_ok=True)
    write(out / "source_files.json", rows)
    write(out / "mapping.json", mapping)

    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True)

    write(out / "git.json", {"head": git("rev-parse", "HEAD").strip(), "branch": git("branch", "--show-current").strip(), "status": git("status", "--short", "--untracked-files=no")})
    (out / "worktree.patch").write_text(git("diff", "--", "lightx2v"))
    shutil.copy2(WORK / "config.json", out / "config.json")
    torch.save(PROJ, WORK / "projections.pt")


def data(scene, k, method):
    p = WORK / "data" / scene
    d = torch.from_numpy(np.load(p / "drafts_raw.npy"))
    geo = json.loads((p / "geometry.json").read_text())
    shape = (geo["num_latent_frames"], 24, 42)
    c = torch.from_numpy(np.load(p / "condition_rows.npy"))
    sigma = json.loads((WORK / "config_snapshot/mapping.json").read_text())[SCENES.index(scene)]["sigma"][k - 1]
    masks = torch.load(p / "native_masks.pt", weights_only=True)
    # Once native freeze submitted a row, its later dense draft is unavailable online.
    # Replace only current/past feature states; keep final d4 as an evaluation label.
    d = d.clone()
    for j in range(k):
        for committed_k in [2, 3]:
            frozen_before = (masks["freeze_at"] == committed_k) & (committed_k < j + 1)
            d[j, frozen_before] = d[committed_k - 1, frozen_before]
    x = features(d[:k], k, shape, c, sigma, method)
    target = np.load(p / f"target_k{k}.npz")
    mu = torch.from_numpy(target["mu"])
    masks = torch.load(p / "native_masks.pt", weights_only=True)
    return d, x, mu - d[k - 1], target, masks


def calibration(test, k, method):
    train = [s for s in SCENES if s != test]
    pooled = []
    errors = []
    directs = []
    for fitted, cal in [train, train[::-1]]:
        d, x, y, t, m = data(fitted, k, method)
        eligible = m["remaining"][k].nonzero().flatten()
        ids = eligible[torch.linspace(0, len(eligible) - 1, min(len(eligible), 12000)).long()]
        model = fit(x[ids], y[ids], 0.1)
        cd, cx, cy, ct, cm = data(cal, k, method)
        pred = predict(cx, model)
        # Future dense is a calibration label, never a deployed feature.
        scale = cd[k - 1].norm(dim=1).median().square()
        err = (cd[k - 1] + pred - cd[3]).square().sum(1) / scale
        derr = (cd[k - 1] - cd[3]).square().sum(1) / scale
        rf = risk_features(cd[k - 1], cd[k - 2], pred)
        active = cm["remaining"][k]
        pooled.append(rf[active])
        errors.append(err[active])
        directs.append(derr[active])
    rf = torch.cat(pooled)
    err = torch.cat(errors)
    derr = torch.cat(directs)
    # Error tolerance fixed using training/cross-fit videos, not held-out test labels.
    tolerance = float(torch.quantile(derr, 0.25))
    # Fit scalar log-error calibration; same fit budget for B/C.
    rm = fit(rf, torch.log1p(err)[:, None], 0.1)
    scores = predict(rf, rm).flatten()
    order = scores.argsort(stable=True)
    good = err <= tolerance
    precision = good[order].float().cumsum(0) / torch.arange(1, len(order) + 1)
    valid = ((precision >= 0.95) & (torch.arange(len(order)) >= 127)).nonzero().flatten()
    threshold = float(scores[order[valid[-1]]]) if len(valid) else -1e9
    return rm, {
        "tolerance": tolerance,
        "score_threshold": threshold,
        "calibration_precision": float(precision[valid[-1]]) if len(valid) else None,
        "calibration_acceptance": float((scores <= threshold).float().mean()),
        "videos": train,
        "precision_target": 0.95,
        "note": "Nested video cross-fit residual models. Risk calibration fitted on pooled OOF errors; threshold in-sample to risk calibrator, test scene untouched.",
    }


def main():
    torch.save(PROJ, WORK / "projections.pt")
    if not (WORK / "config_snapshot/source_files.json").exists():
        audit()
    rows = []
    coverage = []
    rng = np.random.default_rng(20261202)
    for test in SCENES:
        for k in [2, 3]:
            p = WORK / "data" / test
            d, _, _, t, m = data(test, k, "B")
            remain = m["remaining"][k].numpy()
            den = float(t["den"])
            halves = torch.from_numpy(t["halves"])
            hv = torch.from_numpy(t["half_var"])
            mu = torch.from_numpy(t["mu"])
            regions = region_masks(test, (len(d[0]) // 1008, 24, 42))
            v = t["V"]
            s = (d[k - 1] - d[k - 2]).square().sum(1).numpy()
            regions["large_low"] = (s >= np.quantile(s, 0.75)) & (v <= np.quantile(v, 0.25))
            preds = {"A": d[k - 1], "oracle_crosshalf": None}
            for method in ["B", "C", "C_shuffle"]:
                X = []
                Y = []
                for train in SCENES:
                    if train == test:
                        continue
                    td, x, y, _, mtrain = data(train, k, method)
                    eligible = mtrain["remaining"][k].nonzero().flatten()
                    ids = eligible[torch.linspace(0, len(eligible) - 1, min(len(eligible), 12000)).long()]
                    X.append(x[ids])
                    Y.append(y[ids])
                model = fit(torch.cat(X), torch.cat(Y), 0.1)
                _, x, _, _, _ = data(test, k, method)
                delta = predict(x, model)
                preds[method] = d[k - 1] + delta
                rm, cal = calibration(test, k, method)
                model.update(
                    risk_model=rm,
                    calibration=cal,
                    method=method,
                    k=k,
                    fit_videos=[s for s in SCENES if s != test],
                    test_video=test,
                    parameters=int(model["weight"].numel() + model["bias"].numel()),
                    sample_count=24000,
                    alpha=0.1,
                )
                dest = WORK / "checkpoints" / test
                dest.mkdir(parents=True, exist_ok=True)
                torch.save(model, dest / f"{method}_k{k}.pt")
                scores = predict(risk_features(d[k - 1], d[k - 2], delta), rm).flatten()
                accepted = (scores <= cal["score_threshold"]).numpy() & remain
                errors = (preds[method] - d[3]).square().sum(1).numpy() / float(d[k - 1].norm(dim=1).median().square())
                coverage.append(
                    {
                        "scene": test,
                        "k": k,
                        "method": method,
                        "remaining": int(remain.sum()),
                        "extra_accepted": int(accepted.sum()),
                        "fraction_all": float(accepted.mean()),
                        "extra_token_steps": int(accepted.sum() * (4 - k)),
                        "saves_steps": 4 - k,
                        "test_precision": float((errors[accepted] <= cal["tolerance"]).mean()) if accepted.any() else None,
                        **cal,
                    }
                )
                np.savez(p / f"prediction_{method}_k{k}.npz", value=preds[method].numpy(), delta=delta.numpy(), score=scores.numpy(), extra_accepted=accepted)
                print("FIT", test, k, method, "df", model["effective_df"], "cal", cal, "test acceptance", accepted.sum(), flush=True)
            values = {}
            for method, pred in preds.items():
                if method == "oracle_crosshalf":
                    # Mean estimated on one half evaluated only on the other, then swap.
                    error = ((halves[0] - halves[1]).square().sum(1) + (hv[0] + hv[1]) / 2) / den
                    meanerror = (halves[0] - halves[1]).square().sum(1) / den
                else:
                    error = ((pred - halves[0]).square().sum(1) + (pred - halves[1]).square().sum(1) + hv[0] + hv[1]) / (2 * den)
                    meanerror = (pred - mu).square().sum(1) / den
                denseerr = None if pred is None else (pred - d[3]).square().sum(1) / den
                values[method] = error.numpy()
                for region, mask in regions.items():
                    mask = mask & remain
                    ids = np.where(mask)[0]
                    if not len(ids):
                        continue
                    # Paired resampling temporal blocks, not independent neighboring tokens.
                    frameids = ids // 1008
                    times = np.unique(frameids)
                    per = np.array([error.numpy()[ids[frameids == f]].mean() for f in times])
                    boot = np.array([rng.choice(per, len(per)).mean() for _ in range(1000)])
                    rows.append(
                        {
                            "scene": test,
                            "k": k,
                            "region": region,
                            "method": method,
                            "tokens": len(ids),
                            "fraction_all": len(ids) / len(remain),
                            "expected_branch_squaredL2": float(error[mask].mean()),
                            "ci_low": float(np.quantile(boot, 0.025)),
                            "ci_high": float(np.quantile(boot, 0.975)),
                            "mean_target_squaredL2": float(meanerror[mask].mean()),
                            "dense_squaredL2": float(denseerr[mask].mean()) if denseerr is not None else None,
                            "classification": "dense oracle analysis",
                            "normalization": "dense final median norm squared, evaluation only",
                        }
                    )
            for region, mask in regions.items():
                mask = mask & remain
                if not mask.any():
                    continue
                a, b, c, sh = [values[meth][mask].mean() for meth in ["A", "B", "C", "C_shuffle"]]
                print("ERROR", test, k, region, "B/A", b / a, "C/B", c / b, "shuffle/C", sh / c, flush=True)
            np.savez(p / f"errors_k{k}.npz", **values)
            csv_rows(WORK / "offline_metrics.csv", rows)
            csv_rows(WORK / "safe_coverage.csv", coverage)
    write(
        WORK / "offline_complete.json",
        {
            "fits": 18,
            "source_branch_regeneration": False,
            "future_input": False,
            "features": 144,
            "coefficients_per_model": 13920,
            "B_C_shared": 96,
            "B_extra_own": 48,
            "C_extra_context": 48,
            "same_samples": 24000,
            "alpha": 0.1,
        },
    )


if __name__ == "__main__":
    main()
