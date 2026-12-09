# Licensed under the MIT License.

"""Bind a saved NVIDIA device inventory to the GPU labels in a topology capture."""

import csv
import re
from collections.abc import Iterable
from dataclasses import dataclass
from io import StringIO

from .model import _integer
from .topology_import import ImportedNvidiaTopology

_INDEX = re.compile(r"0|[1-9][0-9]*")
_UUID = re.compile(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.IGNORECASE)
_PCI = re.compile(
    r"([0-9a-f]{4}|[0-9a-f]{8}):([0-9a-f]{2}):([0-9a-f]{2})\.([0-7])", re.IGNORECASE
)
_HEADER = ("index", "uuid", "pci.bus_id")


@dataclass(frozen=True, slots=True)
class NvidiaGpuIdentity:
    """A physical GPU index, stable UUID, and canonical PCI bus address."""

    index: int
    uuid: str
    pci_bus_id: str

    def __post_init__(self):
        _integer(self.index, "NVIDIA GPU index", 0)
        if not isinstance(self.uuid, str) or not _UUID.fullmatch(self.uuid):
            raise ValueError(f"GPU{self.index} requires a complete NVIDIA GPU UUID")
        match = (
            _PCI.fullmatch(self.pci_bus_id)
            if isinstance(self.pci_bus_id, str)
            else None
        )
        if match is None or int(match.group(3), 16) > 31:
            raise ValueError(f"GPU{self.index} requires a physical PCI bus address")
        domain, bus, device, function = match.groups()
        object.__setattr__(self, "uuid", "GPU-" + self.uuid[4:].lower())
        object.__setattr__(
            self,
            "pci_bus_id",
            f"{int(domain, 16):08x}:{bus.lower()}:{device.lower()}.{function}",
        )

    @property
    def label(self) -> str:
        return f"GPU{self.index}"


def _inventory_index(inventory):
    by_label, uuids, addresses = {}, set(), set()
    for entry in inventory:
        if not isinstance(entry, NvidiaGpuIdentity):
            raise TypeError("GPU inventory must contain NvidiaGpuIdentity records")
        if entry.label in by_label:
            raise ValueError(f"GPU inventory repeats index {entry.index}")
        if entry.uuid in uuids:
            raise ValueError(f"GPU inventory repeats UUID {entry.uuid!r}")
        if entry.pci_bus_id in addresses:
            raise ValueError(
                f"GPU inventory repeats PCI bus address {entry.pci_bus_id!r}"
            )
        by_label[entry.label] = entry
        uuids.add(entry.uuid)
        addresses.add(entry.pci_bus_id)
    if not by_label:
        raise ValueError("GPU inventory must contain at least one device")
    return by_label


def parse_nvidia_gpu_inventory(text: str) -> tuple[NvidiaGpuIdentity, ...]:
    """Read CSV captured with `nvidia-smi --query-gpu=index,uuid,pci.bus_id`."""
    if not isinstance(text, str):
        raise TypeError("GPU inventory capture must be text")
    entries = []
    try:
        rows = csv.reader(
            StringIO(text.removeprefix("\ufeff")), strict=True, skipinitialspace=True
        )
        for line, cells in enumerate(rows, 1):
            fields = tuple(cell.strip() for cell in cells)
            if not fields or fields == ("",) or (fields == _HEADER and not entries):
                continue
            if len(fields) != 3 or not _INDEX.fullmatch(fields[0]):
                raise ValueError(
                    f"GPU inventory row {line} requires index, UUID, and PCI bus address"
                )
            index, uuid, pci = fields
            entries.append(NvidiaGpuIdentity(int(index), uuid, pci))
    except csv.Error as error:
        raise ValueError("invalid GPU inventory CSV") from error
    return tuple(_inventory_index(entries).values())


def bind_nvidia_gpu_inventory(
    imported: ImportedNvidiaTopology, inventory: Iterable[NvidiaGpuIdentity]
) -> tuple[NvidiaGpuIdentity, ...]:
    """Return physical devices in the selected communicator's GPU label order."""
    if not isinstance(imported, ImportedNvidiaTopology):
        raise TypeError("GPU inventory binding requires an ImportedNvidiaTopology")
    by_label = _inventory_index(inventory)
    missing = [label for label in imported.gpu_labels if label not in by_label]
    if missing:
        raise ValueError(f"GPU inventory is missing selected devices {missing}")
    return tuple(by_label[label] for label in imported.gpu_labels)
