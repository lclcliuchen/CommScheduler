# Licensed under the MIT License.

"""Read saved NVIDIA GPU topology matrices without querying the host."""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .model import Link, Topology
from .topology_selection import select_topology_ranks

_DEVICE = re.compile(r"(?:GPU|NIC|DD)(?:0|[1-9][0-9]*)")
_NVLINK = re.compile(r"NV([1-9][0-9]*)")
_AFFINITY_COLUMNS = {
    ("CPU", "Affinity"): "cpu_affinity",
    ("NUMA", "Affinity"): "numa_affinity",
    ("GPU", "NUMA", "ID"): "gpu_numa_id",
}
_PCI_COSTS = {"PIX": 2, "PXB": 3, "PHB": 4, "NODE": 5, "SYS": 6}


@dataclass(frozen=True, slots=True)
class NvidiaAffinity:
    """The reported CPU and memory affinities for one GPU."""

    cpu_affinity: str | None = None
    numa_affinity: str | None = None
    gpu_numa_id: str | None = None


@dataclass(frozen=True, slots=True)
class ImportedNvidiaTopology:
    """The graph, GPU labels and reported affinities in planner rank order."""

    topology: Topology
    gpu_labels: tuple[str, ...]
    affinities: tuple[NvidiaAffinity, ...] = ()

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
        ranks = tuple(known[label] for label in selected)
        topology = select_topology_ranks(self.topology, ranks)
        affinities = (
            tuple(self.affinities[rank] for rank in ranks) if self.affinities else ()
        )
        return ImportedNvidiaTopology(topology, selected, affinities)


def _header(fields: Sequence[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    device_count = 0
    while device_count < len(fields) and _DEVICE.fullmatch(fields[device_count]):
        device_count += 1
    devices = tuple(fields[:device_count])
    if not any(device.startswith("GPU") for device in devices):
        raise ValueError("topology matrix header must contain GPU columns")
    if len(set(devices)) != len(devices):
        raise ValueError("topology matrix header repeats a device column")

    offset = device_count
    affinity_columns = []
    while offset < len(fields):
        for column, name in _AFFINITY_COLUMNS.items():
            if tuple(fields[offset : offset + len(column)]) == column:
                if name in affinity_columns:
                    raise ValueError(
                        f"topology matrix header repeats {' '.join(column)}"
                    )
                affinity_columns.append(name)
                offset += len(column)
                break
        else:
            raise ValueError(
                f"unknown topology matrix column starting at {fields[offset]!r}"
            )
    return devices, tuple(affinity_columns)


def _weights(code: str, source: str, target: str) -> tuple[int, int]:
    lanes = _NVLINK.fullmatch(code)
    if lanes:
        return int(lanes.group(1)), 1
    if code in _PCI_COSTS:
        return 1, _PCI_COSTS[code]
    raise ValueError(f"invalid connection {code!r} for {source}->{target}")


def _matrix_fields(line: str, devices: int, affinities: int) -> list[str]:
    fields = line.split()
    tokens = [token.strip() for token in line.lstrip().split("\t")]
    matrix = devices + 1  # Include the device label at the start of the row.
    if len(tokens) == matrix + affinities and tokens[:matrix] == fields[:matrix]:
        return tokens
    return fields


def parse_nvidia_smi_topology(text: str) -> ImportedNvidiaTopology:
    """Map a saved `nvidia-smi topo -m` capture to a directed planner graph.

    GPU columns set the planner rank order. NIC and Data Direct fields ensure
    matrix alignment. Each GPU pair reads its own cell. Complete affinity
    columns are recorded independently of the link graph.
    NVn uses n model chunks per round with cost 1. PIX, PXB, PHB, NODE and
    SYS use one model chunk per round with costs 2 through 6. These weights
    do not express measured speed, shared capacity or peer-access support.
    """
    if not isinstance(text, str):
        raise ValueError("topology capture must be text")
    rows = (line for line in text.removeprefix("\ufeff").splitlines() if line.strip())
    devices, affinity_columns = _header(next(rows, "").split())
    gpu_labels = tuple(device for device in devices if device.startswith("GPU"))
    ranks = {label: rank for rank, label in enumerate(gpu_labels)}
    seen = set()
    links, affinities = [], {}
    for line in rows:
        label, *fields = _matrix_fields(line, len(devices), len(affinity_columns))
        if label.casefold() == "legend:" or (label == "NIC" and fields == ["Legend:"]):
            break
        if label not in devices:
            raise ValueError(f"unexpected topology matrix row {label!r}")
        if label in seen:
            raise ValueError(f"topology matrix repeats row {label!r}")
        seen.add(label)
        if not len(devices) <= len(fields) <= len(devices) + len(affinity_columns):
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
        if label in ranks:
            tail = fields[len(devices) :]
            if len(tail) == len(affinity_columns):
                affinities[label] = NvidiaAffinity(
                    **{
                        name: value if value and value.upper() != "N/A" else None
                        for name, value in zip(affinity_columns, tail, strict=True)
                    }
                )
            else:
                affinities[label] = NvidiaAffinity()

    missing = [label for label in gpu_labels if label not in seen]
    if missing:
        raise ValueError(f"topology matrix is missing GPU rows: {', '.join(missing)}")
    return ImportedNvidiaTopology(
        Topology(len(ranks), tuple(links)),
        gpu_labels,
        tuple(affinities[label] for label in gpu_labels),
    )
