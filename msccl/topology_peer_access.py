# Licensed under the MIT License.

"""Restrict modeled routes to peers approved by saved NVIDIA capability matrices."""

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace

from .topology_import import ImportedNvidiaTopology
from .topology_selection import _topology_with_retained_links

_GPU_LABEL = re.compile(r"GPU(?:0|[1-9][0-9]*)")
_PEER_STATUS = frozenset({"OK", "CNS", "GNS", "TNS", "NS", "DR", "U"})


@dataclass(frozen=True, slots=True)
class NvidiaPeerAccess:
    """One reported peer-access capability with both axes in GPU label order."""

    gpu_labels: tuple[str, ...]
    statuses: tuple[tuple[str, ...], ...]

    def __post_init__(self):
        labels = tuple(self.gpu_labels)
        if not labels or any(
            not isinstance(label, str) or _GPU_LABEL.fullmatch(label) is None
            for label in labels
        ):
            raise ValueError("peer access matrix header must contain NVIDIA GPU labels")
        if len(set(labels)) != len(labels):
            raise ValueError("peer access matrix header repeats a GPU column")
        rows = tuple(tuple(row) for row in self.statuses)
        if len(rows) != len(labels) or any(len(row) != len(labels) for row in rows):
            raise ValueError("peer access matrix must have one complete row per GPU")
        for source, row in enumerate(rows):
            for target, status in enumerate(row):
                if source == target and status != "X":
                    raise ValueError(
                        f"peer access diagonal for {labels[source]!r} must be X"
                    )
                if source != target and (
                    not isinstance(status, str) or status not in _PEER_STATUS
                ):
                    raise ValueError(
                        f"invalid peer access status {status!r} for {labels[source]}->{labels[target]}"
                    )
        object.__setattr__(self, "gpu_labels", labels)
        object.__setattr__(self, "statuses", rows)


def parse_nvidia_peer_access(text: str) -> NvidiaPeerAccess:
    """Read a saved `nvidia-smi topo -p2p` result in its GPU column order."""
    if not isinstance(text, str):
        raise TypeError("peer access capture must be text")
    rows = (
        line.split()
        for line in text.removeprefix("\ufeff").splitlines()
        if line.strip()
    )
    labels = tuple(next(rows, ()))
    known = set(labels)
    entries = {}
    for label, *statuses in rows:
        if label.casefold() == "legend:":
            break
        if label not in known:
            raise ValueError(f"unexpected peer access row {label!r}")
        if label in entries:
            raise ValueError(f"peer access matrix repeats row {label!r}")
        entries[label] = tuple(statuses)
    missing = [label for label in labels if label not in entries]
    if missing:
        raise ValueError(f"peer access matrix is missing GPU rows {missing}")
    return NvidiaPeerAccess(labels, tuple(entries[label] for label in labels))


def restrict_nvidia_peer_access(
    imported: ImportedNvidiaTopology, reports: Iterable[NvidiaPeerAccess]
) -> ImportedNvidiaTopology:
    """Keep modeled links whose endpoints report OK in both directions in every probe."""
    if not isinstance(imported, ImportedNvidiaTopology):
        raise TypeError("peer access filtering requires an ImportedNvidiaTopology")
    topology = imported.topology
    labels = imported.gpu_labels
    retained = {(link.source, link.target): link for link in topology.links}
    for report in reports:
        if not isinstance(report, NvidiaPeerAccess):
            raise TypeError("peer access probes must be NvidiaPeerAccess records")
        positions = {label: rank for rank, label in enumerate(report.gpu_labels)}
        missing = [label for label in labels if label not in positions]
        if missing:
            raise ValueError(
                f"peer access report is missing communicator devices {missing}"
            )
        indices = [positions[label] for label in labels]
        retained = {
            (source, target): link
            for (source, target), link in retained.items()
            if report.statuses[indices[source]][indices[target]] == "OK"
            and report.statuses[indices[target]][indices[source]] == "OK"
        }
    if len(retained) == len(topology.links):
        return imported
    return replace(
        imported,
        topology=_topology_with_retained_links(
            topology.ranks, topology.capacity_groups, retained
        ),
    )
