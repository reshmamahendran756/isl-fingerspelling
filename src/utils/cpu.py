"""CPU helpers: how many PHYSICAL cores this machine has.

A "logical CPU" (what os.cpu_count() counts) can be half of a physical core
(hyper-threading: two threads share one core). For PyTorch's matrix maths, one thread
per physical core is usually fastest; more threads just fight over the same core.
"""
import os
from pathlib import Path


def physical_cores() -> int:
    """Number of physical CPU cores (Linux: read from /sys; elsewhere: logical count / 2)."""
    cores = set()
    for topo in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/topology"):
        try:
            cores.add(((topo / "physical_package_id").read_text().strip(),
                       (topo / "core_id").read_text().strip()))
        except OSError:
            continue
    if cores:
        return len(cores)
    return max(1, (os.cpu_count() or 2) // 2)
