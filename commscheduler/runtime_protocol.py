# Licensed under the MIT License.

"""Protocol constants for the pinned legacy CommScheduler runtime."""

from enum import StrEnum

# The interpreter packs the grid iteration into the dependency flag.
_MAX_LOW_LATENCY_GRIDS = 65_536
_MAX_NATIVE_COUNT = 71


class RuntimeProtocol(StrEnum):
    """Protocol names read from the CommScheduler XML `proto` field."""

    SIMPLE = "Simple"
    LL = "LL"
    LL128 = "LL128"

    @property
    def fifo_chunks(self) -> int:
        """Simultaneous physical peer operations in one connection FIFO."""
        # NCCL_STEPS is 8. Simple takes CommScheduler_CHUNKSTEPS (4) per unit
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


def _primitive_chunk_limit(protocol, chunk_bytes):
    payload = protocol.data_bytes_per_step
    return (
        1 if payload is None else max(1, min(_MAX_NATIVE_COUNT, payload // chunk_bytes))
    )


def _batch_profiles(protocol, loop_chunks, lower, upper, largest_count):
    """Enumerate the attained group sizes over aligned byte widths."""
    first = max(1, (lower + loop_chunks - 1) // loop_chunks)
    last = (upper - 1) // loop_chunks
    payload = protocol.data_bytes_per_step
    profiles = []
    for count in range(1, largest_count + 1):
        # The quotient saturates at both ends. For an intermediate cap,
        # payload // chunk_size == count identifies an inclusive interval.
        minimum = (
            first if count == largest_count else max(first, payload // (count + 1) + 1)
        )
        maximum = last if count == 1 else min(last, payload // count)
        if minimum <= maximum:
            profiles.append(count)
    return tuple(profiles)
