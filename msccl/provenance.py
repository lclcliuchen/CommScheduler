# Licensed under the MIT License.

"""Output provenance collected from the fixed collective request."""

from .model import Collective, CustomRequest, Slot


def output_count(request, ranks):
    if isinstance(request, CustomRequest):
        return sum(map(len, request.output_sources))
    return ranks * request.output_count(ranks)


def output_rows(topology, request):
    ranks = topology.ranks
    if isinstance(request, CustomRequest):
        return request.output_sources
    if request.collective is Collective.BROADCAST:
        origins = tuple((Slot(request.root, chunk),) for chunk in range(request.chunks))
        return (origins,) * ranks
    if request.collective is Collective.ALLGATHER:
        origins = tuple(
            (Slot(rank, chunk),)
            for rank in range(ranks)
            for chunk in range(request.chunks)
        )
        return (origins,) * ranks
    if request.collective is Collective.ALLTOALL:
        return tuple(
            tuple(
                (Slot(source, rank * request.chunks + chunk),)
                for source in range(ranks)
                for chunk in range(request.chunks)
            )
            for rank in range(ranks)
        )
    if request.collective is Collective.ALLREDUCE:
        origins = tuple(
            tuple(Slot(source, chunk) for source in range(ranks))
            for chunk in range(request.chunks)
        )
        return (origins,) * ranks
    if request.collective is Collective.REDUCE_SCATTER:
        return tuple(
            tuple(
                tuple(
                    Slot(source, rank * request.chunks + chunk)
                    for source in range(ranks)
                )
                for chunk in range(request.chunks)
            )
            for rank in range(ranks)
        )
    raise ValueError(f"unsupported collective {request.collective.value!r}")
