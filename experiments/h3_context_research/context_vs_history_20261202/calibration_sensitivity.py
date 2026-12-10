"""Train-only tolerance sweep; held-out videos are evaluated without retuning."""

import numpy as np
import torch
from common import SCENES, WORK, csv_rows
from features import fit, predict, risk_features
from offline import data

torch.set_num_threads(4)
rows = []
for test in SCENES:
    for method in ["B", "C"]:
        already = {q: None for q in [0.25, 0.5, 0.75, 0.9]}
        for k in [2, 3]:
            train = [s for s in SCENES if s != test]
            rf = []
            errs = []
            direct = []
            for fitted, cal in [train, train[::-1]]:
                d, x, y, t, m = data(fitted, k, method)
                eligible = m["remaining"][k].nonzero().flatten()
                ids = eligible[torch.linspace(0, len(eligible) - 1, 12000).long()]
                model = fit(x[ids], y[ids], 0.1)
                cd, cx, cy, ct, cm = data(cal, k, method)
                p = predict(cx, model)
                scale = cd[k - 1].norm(dim=1).median().square()
                active = cm["remaining"][k]
                rf.append(risk_features(cd[k - 1], cd[k - 2], p)[active])
                errs.append(((cd[k - 1] + p - cd[3]).square().sum(1) / scale)[active])
                direct.append(((cd[k - 1] - cd[3]).square().sum(1) / scale)[active])
            rf = torch.cat(rf)
            err = torch.cat(errs)
            derr = torch.cat(direct)
            rm = fit(rf, torch.log1p(err)[:, None], 0.1)
            score = predict(rf, rm).flatten()
            order = score.argsort(stable=True)
            d, x, y, t, m = data(test, k, method)
            val = np.load(WORK / "data" / test / f"prediction_{method}_k{k}.npz")
            delta = torch.from_numpy(val["delta"])
            ts = torch.from_numpy(val["score"])
            scale = d[k - 1].norm(dim=1).median().square()
            te = (d[k - 1] + delta - d[3]).square().sum(1) / scale
            for q in [0.25, 0.5, 0.75, 0.9]:
                tol = torch.quantile(derr, q)
                good = err <= tol
                precision = good[order].float().cumsum(0) / torch.arange(1, len(err) + 1)
                valid = ((precision >= 0.95) & (torch.arange(len(err)) >= 127)).nonzero().flatten()
                threshold = float(score[order[valid[-1]]]) if len(valid) else -1e9
                accepted = (ts <= threshold) & m["remaining"][k]
                if already[q] is None:
                    already[q] = torch.zeros_like(accepted)
                accepted &= ~already[q]
                already[q] |= accepted
                diff = (m["freeze_at"] - k).clamp_min(0)
                steps = int(diff[accepted].sum())
                n = len(accepted)
                rows.append(
                    {
                        "scene": test,
                        "k": k,
                        "method": method,
                        "training_direct_error_quantile": q,
                        "tolerance": float(tol),
                        "threshold": threshold,
                        "calibration_precision": float(precision[valid[-1]]) if len(valid) else None,
                        "extra_accepted": int(accepted.sum()),
                        "fraction_full": float(accepted.float().mean()),
                        "test_precision": float((te[accepted] <= tol).float().mean()) if accepted.any() else None,
                        "saves_one_forward": int(((diff == 1) & accepted).sum()),
                        "saves_two_forwards": int(((diff == 2) & accepted).sum()),
                        "extra_token_steps": steps,
                        "classification": "dense oracle analysis; threshold label calibration only; not online speed",
                    }
                )
                print("SENSITIVITY", rows[-1], flush=True)
            csv_rows(WORK / "calibration_sensitivity.csv", rows)
