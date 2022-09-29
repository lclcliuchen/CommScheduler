# Licensed under the MIT License.

"""Read saved NVIDIA GPU topology matrices without querying the host."""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .model import Link, Topology
from .topology_selection import select_topology_ranks

_DEVICE = re.compile(r"(?:GPU|NIC|DD)(?:0|[1-9][0-9]*)")
_NVLINK = re.compile(r"NV([1-9][0-9]*)")
_AFFINITY_COLUMNS = (
    ("CPU", "Affinity"),
    ("NUMA", "Affinity"),
    ("GPU", "NUMA", "ID"),
)
_PCI_COSTS = {"PIX": 2, "PXB": 3, "PHB": 4, "NODE": 5, "SYS": 6}


@dataclass(frozen=True, slots=True)
class ImportedNvidiaTopology:
    """The graph and the original GPU labels in planner rank order."""

    topology: Topology
    gpu_labels: tuple[str, ...]

    def select_devices(self, devices: Iterable[str]) -> "ImportedNvidiaTopology":
        """Keep the requested GPU labels in local communicator rank order."""
        if isinstance(devices, str):
            raise TypeError("visible GPU devices must be a sequence of labels")
        selected = tuple(devices)
        known = {label: rank for rank, label in enumerate(self.gpu_labels)}
        if not selected:
            raise ValueError("visible GPU selection requires at least one device")
        if any(not isinstance(label, str) for label in selected):
            raise ValueError("visible GPU labels must be strings")
        if len(set(selected)) != len(selected):
            raise ValueError("visible GPU labels must be distinct")
        for label in selected:
            if label not in known:
                raise ValueError(f"unknown GPU label {label!r} in topology capture")
        topology = select_topology_ranks(
            self.topology, (known[label] for label in selected)
        )
        return ImportedNvidiaTopology(topology, selected)


def _header(fields: Sequence[str]) -> tuple[tuple[str, ...], int]:
    device_count = 0
    while device_count < len(fields) and _DEVICE.fullmatch(fields[device_count]):
        device_count += 1
    devices = tuple(fields[:device_count])
    if not any(device.startswith("GPU") for device in devices):
        raise ValueError("topology matrix header must contain GPU columns")
    if len(set(devices)) != len(devices):
        raise ValueError("topology matrix header repeats a device column")

    offset = device_count
    seen = set()
    while offset < len(fields):
        for column in _AFFINITY_COLUMNS:
            if tuple(fields[offset : offset + len(column)]) == column:
                if column in seen:
                    raise ValueError(
                        f"topology matrix header repeats {' '.join(column)}"
                    )
                seen.add(column)
                offset += len(column)
                break
        else:
            raise ValueError(
                f"unknown topology matrix column starting at {fields[offset]!r}"
            )
    return devices, len(seen)


def _weights(code: str, source: str, target: str) -> tuple[int, int]:
    lanes = _NVLINK.fullmatch(code)
    if lanes:
        return int(lanes.group(1)), 1
    if code in _PCI_COSTS:
        return 1, _PCI_COSTS[code]
    raise ValueError(f"invalid connection {code!r} for {source}->{target}")


def parse_nvidia_smi_topology(text: str) -> ImportedNvidiaTopology:
    """Map a saved `nvidia-smi topo -m` capture to a directed planner graph.

    GPU columns set the planner rank order. NIC, Data Direct and affinity
    columns affect matrix alignment only. Each GPU pair reads its own cell.
    NVn uses n model chunks per round with cost 1. PIX, PXB, PHB, NODE and
    SYS use one model chunk per round with costs 2 through 6. These weights
    do not express measured speed, shared capacity or peer-access support.
    """
    if not isinstance(text, str):
        raise ValueError("topology capture must be text")
    rows = (
        line.split()
        for line in text.removeprefix("\ufeff").splitlines()
        if line.strip()
    )
    devices, affinity_count = _header(next(rows, ()))
    gpu_labels = tuple(device for device in devices if device.startswith("GPU"))
    ranks = {label: rank for rank, label in enumerate(gpu_labels)}
    seen = set()
    links = []
    for label, *fields in rows:
        if label.casefold() == "legend:" or (label == "NIC" and fields == ["Legend:"]):
            break
        if label not in devices:
            raise ValueError(f"unexpected topology matrix row {label!r}")
        if label in seen:
            raise ValueError(f"topology matrix repeats row {label!r}")
        seen.add(label)
        if len(fields) < len(devices) or len(fields) > len(devices) + affinity_count:
            raise ValueError(
                f"topology matrix row {label!r} has the wrong number of fields"
            )
        for target, code in zip(devices, fields):
            if label == target:
                if code != "X":
                    raise ValueError(
                        f"topology matrix diagonal for {label!r} must be X"
                    )
            else:
                capacity, cost = _weights(code, label, target)
                if label in ranks and target in ranks:
                    links.append(Link(ranks[label], ranks[target], capacity, cost))

    missing = [label for label in gpu_labels if label not in seen]
    if missing:
        raise ValueError(f"topology matrix is missing GPU rows: {', '.join(missing)}")
    return ImportedNvidiaTopology(Topology(len(ranks), tuple(links)), gpu_labels)
