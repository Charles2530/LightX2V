"""Bounded two-rank kernel, NCCL and object-gather diagnostic before retry."""

import argparse
import json
import os
import time
from datetime import timedelta
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch-record", type=Path, required=True)
    parser.add_argument("--workload-record", type=Path, required=True)
    args = parser.parse_args()
    import torch
    import torch.distributed as dist

    rank = int(os.environ["RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=timedelta(seconds=45))
    tensor = torch.ones(1024, device="cuda") * (rank + 1)
    dist.all_reduce(tensor)
    torch.cuda.synchronize()
    assert float(tensor.sum()) == 3072.0
    objects = [None] * 2
    dist.all_gather_object(objects, {"rank": rank, "sum": float(tensor.sum()), "shape_payload": list(range(2000))})
    assert [item["rank"] for item in objects] == [0, 1]
    host = tensor.cpu()
    assert float(host.sum()) == 3072.0
    dist.barrier()
    print("COLLECTIVE_PROBE_PASS", rank, flush=True)
    dist.destroy_process_group()
    torch.cuda.synchronize()
    if rank == 0:
        record = json.loads(args.launch_record.read_text())
        record.update(end=time.monotonic(), scope="two-rank kernels and NCCL/object collectives complete; teardown separate")
        args.workload_record.write_text(json.dumps(record, indent=2) + "\n")
    time.sleep(4)


if __name__ == "__main__":
    main()
