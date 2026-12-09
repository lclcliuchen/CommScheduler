# Licensed under the MIT License.

"""Calculate peer payload and proxy steps for a low-latency XML call."""

from dataclasses import dataclass

from .catalog import CatalogQuery, _selector_upper_bytes
from .message import _check_program_query
from .runtime_protocol import RuntimeProtocol, _primitive_chunk_limit
from .runtime_reader import (
    RuntimeProgram,
    _program_for_message,
    validate_runtime_program,
)


@dataclass(frozen=True, slots=True)
class RuntimePeerTraffic:
    """One directed channel connection at a particular call size."""

    channel: int
    source: int
    target: int
    send_chunks_per_instruction: tuple[int, ...]
    receive_chunks_per_instruction: tuple[int, ...]
    primitives_per_grid: int
    proxy_steps: int
    payload_bytes: int


@dataclass(frozen=True, slots=True)
class RuntimeTraffic:
    """Native peer work under the default LL or LL128 byte-step profile."""

    name: str
    protocol: RuntimeProtocol
    message_bytes: int
    chunk_bytes: int
    grid_iterations: int
    last_grid_chunk_bytes: int
    primitive_chunk_limit: int
    by_peer: tuple[RuntimePeerTraffic, ...]

    @property
    def total_payload_bytes(self) -> int:
        return sum(peer.payload_bytes for peer in self.by_peer)


def inspect_runtime_traffic(
    program: RuntimeProgram, query: CatalogQuery
) -> RuntimeTraffic:
    """Verify and count each peer operation at the call's actual packet size."""
    if not isinstance(program, RuntimeProgram) or not isinstance(query, CatalogQuery):
        raise TypeError("traffic inspection requires a RuntimeProgram and CatalogQuery")
    stats = program.stats
    payload = stats.protocol.data_bytes_per_step
    if payload is None:
        raise ValueError("runtime traffic inspection requires LL or LL128")
    width, grid_width = _check_program_query(program, query)
    if query.message_bytes >= _selector_upper_bytes(
        query.collective, query.element_bytes
    ):
        raise ValueError(
            f"total call {query.selection_unit} exceed the selector's signed integer range"
        )
    if query.collective == "alltoall" and stats.name == "2D":
        raise ValueError("native 2D AllToAll selects a different execution path")

    chunk_bytes = width * query.element_bytes
    maximum = _primitive_chunk_limit(stats.protocol, chunk_bytes)
    grid_iterations = (width + grid_width - 1) // grid_width
    last_grid_chunk_bytes = chunk_bytes - (grid_iterations - 1) * payload
    aligned = _program_for_message(program, chunk_bytes)
    validate_runtime_program(aligned, request=query.request)
    by_peer = []
    for peer in aligned._peer_instructions:
        primitives = sum((count + maximum - 1) // maximum for count in peer.sends)
        by_peer.append(
            RuntimePeerTraffic(
                peer.channel,
                peer.source,
                peer.target,
                peer.sends,
                peer.receives,
                primitives,
                grid_iterations * primitives,
                sum(peer.sends) * chunk_bytes,
            )
        )
    return RuntimeTraffic(
        stats.name,
        stats.protocol,
        query.message_bytes,
        chunk_bytes,
        grid_iterations,
        last_grid_chunk_bytes,
        maximum,
        tuple(by_peer),
    )
