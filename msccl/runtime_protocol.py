# Licensed under the MIT License.

"""Protocol constants for the pinned legacy MSCCL runtime."""

from enum import StrEnum

# The interpreter packs the grid iteration into the dependency flag.
_MAX_LOW_LATENCY_GRIDS = 65_536


class RuntimeProtocol(StrEnum):
    """Protocol names read from the MSCCL XML `proto` field."""

    SIMPLE = "Simple"
    LL = "LL"
    LL128 = "LL128"

    @property
    def fifo_chunks(self) -> int:
        """Unit-chunk peer operations allowed in one connection FIFO."""
        # NCCL_STEPS is 8. Simple takes MSCCL_CHUNKSTEPS (4) per unit
        # operation. LL and LL128 use one step each.
        return 2 if self is RuntimeProtocol.SIMPLE else 8

    @property
    def max_step_dependencies(self) -> int:
        """Dependences within the minimum worker count of the supported profiles."""
        # LL has at least two 32-thread warps. Simple adds a sync warp;
        # the existing 96-dependency bound is also within LL128's minimum.
        return 64 if self is RuntimeProtocol.LL else 96

    @property
    def data_bytes_per_step(self) -> int | None:
        """Default low-latency payload size after excluding flag bytes."""
        # init.cc sizes buffers from the maximum workers and line counts.
        # primitives.h divides by NCCL_STEPS and discards per-line flags.
        if self is RuntimeProtocol.LL:
            return 8 * 512 * 8
        if self is RuntimeProtocol.LL128:
            return 120 * 640 * 8 * 15 // 16
        return None


def _runtime_protocol(value: RuntimeProtocol | str) -> RuntimeProtocol:
    try:
        return RuntimeProtocol(value)
    except ValueError as error:
        raise ValueError("runtime protocol must be Simple, LL, or LL128") from error


def _grid_window_upper(protocol, loop_chunks, upper):
    step = protocol.data_bytes_per_step
    if step is None:
        return upper
    return min(upper, step * loop_chunks * _MAX_LOW_LATENCY_GRIDS + 1)
