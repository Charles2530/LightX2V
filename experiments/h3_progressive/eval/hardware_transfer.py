"""Record PCIe link state and pinned H2D bandwidth, one GPU at a time."""

import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import torch


def main():
    output = Path(__file__).parents[1] / "stage1/hardware_transfer.json"
    root = ET.fromstring(subprocess.check_output(["nvidia-smi", "-q", "-x"], timeout=10))
    identities = []
    for gpu in root.findall("gpu"):
        identities.append(
            {
                "uuid": gpu.findtext("uuid"),
                "name": gpu.findtext("product_name"),
                "pci": gpu.findtext("pci/pci_bus_id"),
                "pcie_gen_current": gpu.findtext("pci/pci_gpu_link_info/pcie_gen/current_link_gen"),
                "pcie_gen_max": gpu.findtext("pci/pci_gpu_link_info/pcie_gen/max_link_gen"),
                "pcie_width_current": gpu.findtext("pci/pci_gpu_link_info/link_widths/current_link_width"),
                "pcie_width_max": gpu.findtext("pci/pci_gpu_link_info/link_widths/max_link_width"),
            }
        )
        if gpu.findall("processes/process_info"):
            raise RuntimeError("Hardware benchmark needs idle GPUs")
    rows = []
    for device in range(torch.cuda.device_count()):
        torch.cuda.set_device(device)
        host = torch.empty(1024**3, dtype=torch.uint8, pin_memory=True)
        host.fill_(17)
        target = torch.empty_like(host, device=f"cuda:{device}")
        for _ in range(2):
            target.copy_(host, non_blocking=True)
        torch.cuda.synchronize()
        values = []
        for _ in range(5):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            target.copy_(host, non_blocking=True)
            end.record()
            end.synchronize()
            ms = start.elapsed_time(end)
            values.append({"elapsed_ms": ms, "gib_s": 1000 / ms})
        rows.append({"device": device, **identities[device], "bytes": host.numel(), "pinned": host.is_pinned(), "h2d": values, "copied_value_verified": int(target[0]) == 17 and int(target[-1]) == 17})
        del host, target
        torch.cuda.empty_cache()
    output.write_text(json.dumps({"protocol": "two warmup copies + five measured 1 GiB copies, serial GPUs", "devices": rows}, indent=2) + "\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
