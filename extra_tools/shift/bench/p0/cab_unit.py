"""Independent FP32 formula check of upstream CAB, including endpoint branches."""

import torch
from cab import official

torch.manual_seed(722010)
maxerr = 0.0
for n in (4, 6, 8, 10, 12, 14):
    for b in (3.0, 12.0):
        u = torch.linspace(1, 0, n + 1)
        nodes = b * u / (1 + (b - 1) * u)
        solver = official(nodes.tolist())
        x = torch.randn(2048) * 0.1
        eps = []
        ds = []
        prev = None
        for k in range(n):
            v = torch.randn_like(x) * 0.1
            q, qn = nodes[k : k + 2]
            a = 1 - q
            rho = q / a.clamp_min(1e-12)
            rhon = qn / (1 - qn).clamp_min(1e-12)
            dt = rhon - rho
            e = x - a * v
            if k == 0:
                expected = x + (q - qn) * v
            elif k == 1:
                expected = x + (q - qn) * (1.5 * v - 0.5 * prev)
            else:
                ratio = dt / ds[-1]
                y = x / a
                pred = y + dt * ((1 + 0.5 * ratio) * e - 0.5 * ratio * eps[-1])
                ext = (1 + ds[-1] / ds[-2]) * eps[-1] - ds[-1] / ds[-2] * eps[-2]
                expected = (1 - qn) * (pred + 0.9 * dt * (e - ext))
            out = solver.step(-v, solver.timesteps[k], x, return_dict=False)[0]
            maxerr = max(maxerr, float((out - expected).abs().max()))
            assert torch.equal(out, expected)
            prev = v
            eps.append(e)
            ds.append(dt)
            x = out
        assert solver.step_index == n and torch.isfinite(x).all()
print("PASS upstream CAB including sigma=1,0; maximum error", maxerr)
