"""Load the pinned upstream CAB scheduler without changing its update rule."""

import hashlib
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

COMMIT = "941180a3fa257aa3bc8bbb9096125fa488006e5d"
SHA256 = "097fef756cf51657e68e15dc27b7fdbfb91d5c617fd66893a6de89c595565c85"


def official(nodes, device="cpu"):
    path = Path(os.environ["R"]) / "sources/scheduling_cab.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise RuntimeError("Upstream CAB source checksum mismatch")
    name = "diffusers.schedulers.scheduling_cab_p0"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    cls = sys.modules[name].CABScheduler
    scheduler = cls(solver_order=2, theta=0.9, prediction_type="flow_prediction", use_flow_sigmas=True)
    # Upstream removes the last input node and appends zero. Including the
    # terminal zero preserves precisely the N native intervals and their NFE.
    scheduler.set_timesteps(sigmas=np.array(nodes), device=device)
    assert scheduler.num_inference_steps == len(nodes) - 1
    np.testing.assert_array_equal(scheduler.sigmas.cpu().numpy(), np.array(nodes, dtype=np.float32))
    return scheduler
