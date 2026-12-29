"""Recompute paired latent errors and decoded metrics using the established protocol."""

import numpy as np
import torch
from data import budgets, ext, metadata, methods, previous, pure, read, root, save

torch.set_num_threads(1)


def gm(a):
    return np.exp(np.log(a).mean()) if np.all(a > 0) else 0.0


def artifacts(folder):
    out = folder / "budget"
    features = {k: v.astype(float) for f in out.glob("features*.npz") for k, v in np.load(f).items()}
    traces = {k: v.astype(float) for f in out.glob("traces*.npz") for k, v in np.load(f).items()}
    scores = {r["key"]: r for f in out.glob("metrics*.csv") for r in read(f)}
    return features, traces, scores


def load(folder, row):
    return torch.load(folder / f"latent/{row['key']}.pt", map_location="cpu", weights_only=True)


def bands(e):
    # Native H3 packing stores one 2x2 spatial block per token, with spatial patch entries last.
    # The block average is an orthogonal projection, with no fitted cutoff.
    z = e.double().reshape(-1, 24, 4)
    lo = z.mean(2, keepdim=True).expand_as(z)
    hi = z - lo
    low, high = float(lo.square().mean()), float(hi.square().mean())
    np.testing.assert_allclose(low + high, float(e.double().square().mean()), rtol=1e-12, atol=1e-14)
    return low, high


def evaluate():
    meta = metadata()
    raw = {folder: artifacts(folder) for folder in (ext, previous, pure, root)}
    groups = {(n, m): [] for n, ms in methods.items() for m in ms}
    nfe = []
    trace = {}
    metrics = ("G", "video_mse", "audio_mse", "video_low", "video_high", "edge", "abs_log_edge", "clip", "clap", "v_d2", "a_d2", "sync_gap")
    for seed in range(722001, 722017):
        rf, rr = meta[seed, 200, "Ref"]
        target = load(rf, rr)
        for n, m in groups:
            folder, rec = meta[seed, n, m]
            key = rec["key"]
            logical = f"{rec['name']}_{seed}_n{n}_{m}"
            assert rec["noise"] == rr["noise"] and rec["prompt"] == rr["prompt"] and rec["nfe"] == n
            if folder == root:
                for b, arr in zip((12.0, 3.0), rec["sigma"]):
                    u = torch.linspace(1.0, 0.0, n + 1)
                    assert torch.equal(torch.tensor(arr), b * u / (1 + (b - 1) * u))
            feat, traces, scores = raw[folder]
            z = scores[key]
            assert z["method"] == rec["method"] and int(z["seed"]) == seed
            x = load(folder, rec)
            err = [p.double() - t.double() for p, t in zip(x, target)]
            v, a = [float(p.square().mean()) for p in err]
            if "mse" in rec:
                np.testing.assert_allclose([v, a], rec["mse"], atol=1e-12, rtol=1e-9)
            low, high = bands(err[0])
            row = dict(key=logical, source_key=key, name=rec["name"], seed=seed, steps=n, method=m, video_mse=v, audio_mse=a, G=np.sqrt(v * a), video_low=low, video_high=high)
            row.update({k: float(z[k]) for k in ("edge", "clip", "clap", "motion", "rms_db")})
            row["abs_log_edge"] = abs(np.log(row["edge"] / float(raw[rf][2][rr["key"]]["edge"])))
            for ch in "va":
                row[ch + "_d2"] = np.sum((feat[key + "_" + ch] - raw[rf][0][rr["key"] + "_" + ch]) ** 2)
            path = folder / f"budget/{key}.mp4"
            assert path.exists()
            row["mp4"] = str(path.relative_to(root.parent))
            groups[n, m].append(row)
            trace[logical] = traces[key]
            nfe.append(
                dict(key=logical, source_key=key, steps=n, observed=rec["nfe"], new=int(folder == root), trajectory=rec.get("trajectory", key), extra=0, alias=int(logical != key), noise=rr["noise"])
            )
    stats = []
    samples = []
    for (n, m), rows in groups.items():
        motion, onset = np.stack([trace[r["key"]] for r in rows], axis=1)
        corr = np.corrcoef(motion, onset)[:16, 16:]
        for i, row in enumerate(rows):
            row.update(sync=corr[i, i], mismatch=np.delete(corr[i], i).mean())
            row["sync_gap"] = row["sync"] - row["mismatch"]
        summary = dict(steps=n, method=m)
        for key in metrics:
            a = np.array([r[key] for r in rows])
            assert np.isfinite(a).all()
            summary[key] = gm(a) if key in metrics[:5] else a.mean()
        samples += rows
        stats.append(summary)
        print(n, m, *[round(summary[k], 6) for k in metrics])
    idx = np.random.default_rng(722001).integers(16, size=(20000, 16))
    effects = []
    for n in budgets:
        for m in methods[n]:
            for baseline in methods[n]:
                if m == baseline:
                    continue
                for metric in metrics:
                    x, y = [np.array([r[metric] for r in groups[n, q]]) for q in (m, baseline)]
                    relative = metric in metrics[:5]
                    d = np.log(x / y) if relative else x - y

                    def scale(t):
                        return 100 * np.expm1(t) if relative else t

                    lo, hi = scale(np.quantile(d[idx].mean(1), [0.025, 0.975]))
                    smaller = relative or metric in ("abs_log_edge", "v_d2", "a_d2")
                    effects.append(
                        dict(
                            steps=n,
                            method=m,
                            vs=baseline,
                            metric=metric,
                            mean=scale(d.mean()),
                            lo=lo,
                            hi=hi,
                            median=scale(np.median(d)),
                            wins=int(sum(d < 0 if smaller else d > 0)),
                            ties=int(sum(d == 0)),
                        )
                    )
    save("samples.csv", samples)
    save("summary.csv", stats)
    save("effects.csv", effects)
    save("paired.csv", [r for r in effects if r["method"] == "Last" and r["vs"] in ("A2", "PhysLast", "W", "CAB")])
    save("nfe.csv", nfe)
    for n in budgets:
        save(f"summary{n}.csv", [r for r in stats if r["steps"] == n])
    return samples, stats, effects


if __name__ == "__main__":
    evaluate()
