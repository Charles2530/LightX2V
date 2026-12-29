"""Independent random-trajectory checks against direct projective coordinates."""

import json
import os
from pathlib import Path

import torch
from dynashift.projective import projective_parameters, projective_update

torch.manual_seed(722001)
worst = 0.0
worst64 = 0.0
elements = 0
for n in (4, 6, 8, 10, 12, 14):
    for b in (12.0, 3.0):
        u = torch.linspace(1, 0, n + 1, dtype=torch.float64)
        sig = b * u / (1 + (b - 1) * u)
        for method in ("Last", "PhysLast", "W", "A2"):
            x = torch.randn(4096) * 0.1
            xd = x.double()
            vp = rp = xp = None
            vpd = rpd = xpd = None
            for k in range(n):
                v = torch.randn_like(x) * 0.1
                vd = v.double()
                h = float(sig[k] - sig[k + 1])
                kw = {}
                s = 1.0 if method == "A2" or (method == "PhysLast" and k == n - 1) else max(1.0, b / (n - 1)) if k == n - 1 else b
                if k:
                    w, beta = projective_parameters(*map(float, sig[k - 1 : k + 2]), s)
                    kw = dict(weight=w, beta=0 if method == "W" else beta, previous_velocity=vp, previous_correction=rp)
                y, r = projective_update(x, v, h, **kw)
                if not k:
                    truth = x.double() + h * v.double()
                    truth64 = xd + h * vd
                    rd = torch.zeros_like(vd)
                elif method == "W":
                    truth = x.double() + h * (v.double() + w * (v.double() - vp.double()))
                    rd = w * (vd - vpd)
                    truth64 = xd + h * (vd + rd)
                else:
                    p, a, c = map(float, sig[k - 1 : k + 2])

                    def j(q):
                        return 1 - (1 - 1 / s) * q

                    def direct(X, V, XP, VP):
                        return X + h * (V + w * (j(a) * V - j(p) * VP - (1 - 1 / s) * (X - XP)) / j(a))

                    truth = direct(x.double(), v.double(), xp.double(), vp.double())
                    truth64 = direct(xd, vd, xpd, vpd)
                    rd = w * (vd - vpd) - beta * rpd
                    recurrence64 = xd + h * (vd + rd)
                    worst64 = max(worst64, float((truth64 - recurrence64).abs().max()))
                worst = max(worst, float((y.double() - truth).abs().max()))
                xp, vp, rp = x, v, r
                x = y
                xpd, vpd, rpd = xd, vd, rd
                xd = truth64
                elements += x.numel()
assert worst < 1e-6 and worst64 < 1e-12, (worst, worst64)
result = dict(elements=elements, fp32_abs_max=worst, fp64_abs_max=worst64)
print("PASS", json.dumps(result))
(Path(os.environ["R"]) / "logs/unit.json").write_text(json.dumps(result))
