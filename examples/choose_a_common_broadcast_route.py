# Licensed under the MIT License.

"""Find the broadcast route that minimizes the worst fabric time estimate."""

import argparse
import json
from pathlib import Path

from commscheduler import (
    Link,
    LinkPerformance,
    PerformanceProfile,
    Request,
    Slot,
    Topology,
    broadcast_as_custom_plan,
    export_commscheduler_xml,
    performance_profile_document,
    propose_variant_plans,
    read_commscheduler_xml,
    select_variant_plan,
    synthesize_variant_layouts_by_cost,
    verify_runtime_replay,
)
from commscheduler.io import custom_collective_document, plan_document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, help="save the profiles and checked plans"
    )
    args = parser.parse_args()
    graph = Topology(
        5,
        (Link(0, 1), Link(0, 2), Link(0, 3), Link(1, 4), Link(2, 4), Link(3, 4)),
    )
    profiles = {
        name: PerformanceProfile(
            graph,
            tuple(
                LinkPerformance(link.source, link.target, startup, 1_000_000_000)
                for link, startup in zip(graph.links, startups, strict=True)
            ),
        )
        for name, startups in (
            ("normal", (0, 0, 0, 0, 100, 30)),
            ("maintenance", (0, 0, 0, 100, 0, 30)),
        )
    }
    request = Request("broadcast", 1, root=0)
    size = {"count": 2, "element_bytes": 4}
    candidates = propose_variant_plans(profiles, request, **size)
    draft = select_variant_plan((item.plan for item in candidates), profiles, **size)
    result = synthesize_variant_layouts_by_cost(
        request, profiles, max_rounds=2, timeout_ms=4000, **size
    )
    if result.status != "optimal":
        raise ValueError(f"the expected optimum was not proven: {result.status}")

    custom = broadcast_as_custom_plan(result.plan)
    document = export_commscheduler_xml(custom)
    replay = verify_runtime_replay(
        custom,
        read_commscheduler_xml(document),
        ((41, -17), (), (), (), ()),
        dtype="int32",
        elements_per_chunk=2,
    ).runtime
    expected_values = ((41, -17),) * 5
    expected_origins = (((Slot(0, 0),), (Slot(0, 1),)),) * 5
    if (replay.values, replay.origins) != (expected_values, expected_origins):
        raise ValueError("broadcast returned a different value or source offset")

    if args.directory is not None:
        args.directory.mkdir(mode=0o700)
        documents = {
            f"{name}.json": performance_profile_document(profile)
            for name, profile in profiles.items()
        }
        documents.update(
            {
                "draft.json": plan_document(draft.plan),
                "optimal.json": plan_document(result.plan),
                "custom.json": custom_collective_document(custom.request),
            }
        )
        for name, value in documents.items():
            (args.directory / name).write_text(
                json.dumps(value, indent=2) + "\n", encoding="utf-8"
            )
        (args.directory / "broadcast.xml").write_text(document, encoding="utf-8")

    print(
        json.dumps(
            {
                "draft_worst_duration_ns": draft.candidates[
                    draft.selected_index
                ].estimate.worst_duration_ns,
                "proven_worst_duration_ns": result.upper_bound_ns,
                "lower_bound_ns": result.lower_bound_ns,
                "by_variant_ns": {
                    name: cost.duration_ns for name, cost in result.cost.by_variant
                },
                "last_hop_source": next(
                    operation.source.rank
                    for operations in result.plan.rounds
                    for operation in operations
                    if operation.target.rank == 4
                ),
                "values": replay.values,
                "checked_origins": sum(map(len, replay.origins)),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
