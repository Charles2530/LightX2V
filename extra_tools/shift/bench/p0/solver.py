"""Request-local coefficients and histories for the H3 P0 experiment."""

from dynashift.projective import projective_parameters, projective_update


def coefficients(nodes, b, method):
    n = len(nodes) - 1
    result = [(0.0, 0.0)]
    for k in range(1, n):
        if method == "A2" or (method == "PhysLast" and k == n - 1):
            s = 1.0
        else:
            s = max(1.0, b / (n - 1)) if k == n - 1 else b
        w, beta = projective_parameters(*nodes[k - 1 : k + 2], s)
        result.append((w, 0.0 if method == "W" else beta))
    return result


def step(s, method, history, parameters, forks):
    k = s.step_index
    for channel in ("video", "audio"):
        start = getattr(s.layout, "num_condition_" + channel + "_rows")
        x = getattr(s, channel + "_latents")[start:]
        v = getattr(s, channel + "_noise_pred")[start:].float()
        nodes, coeff = parameters[channel]
        h = nodes[k] - nodes[k + 1]
        vp, rp = history.get(channel, (None, None))
        w, beta = coeff[k]
        args = dict(previous_velocity=vp, previous_correction=rp)
        if method == "Last" and k == s.infer_steps - 1:
            w0, beta0 = projective_parameters(*nodes[k - 1 : k + 2], 1.0)
            forks[channel] = projective_update(x, v, h, weight=w0, beta=beta0, **args)[0]
        y, r = projective_update(x, v, h, weight=w, beta=beta, **args)
        history[channel] = (v.clone(), r)
        x.copy_(y)
