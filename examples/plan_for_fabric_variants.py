# Licensed under the MIT License.

"""Verify one scatter schedule on normal and maintenance fabrics."""

import json
from dataclasses import asdict, replace

from commscheduler import CapacityGroup, Link, Topology, compile_plan, replay_plan
from commscheduler.io import read_custom_collective, topology_document
from commscheduler.robust import (
    certify_variant_bounds,
    inspect_variant_topologies,
    plan_for_variants,
    validate_across_variants,
    validate_variant_bounds,
)


def main():
    outgoing = (Link(0, 1, 2), Link(0, 2, 2))
    variants = {
        "normal": Topology(3, (*outgoing, Link(2, 1, 2, 3))),
        "maintenance": Topology(
            3,
            (*outgoing, Link(1, 2, 2, 3)),
            (CapacityGroup("shared-uplink", 1, ((0, 1), (0, 2))),),
        ),
    }
    spec = {
        "format": "commscheduler.collective/v2",
        "input_counts": [4, 0, 0],
        "output_sources": [[], [[[0, 0]], [[0, 1]]], [[[0, 2]], [[0, 3]]]],
    }
    request = read_custom_collective(spec)
    values = ((11, -7, 31, 23), (), ())
    nominal = compile_plan(variants["normal"], request)
    try:
        validate_across_variants(nominal, variants)
    except ValueError as error:
        nominal_failure = str(error)
    else:
        raise RuntimeError("Expected the maintenance fabric to reject the nominal plan")

    common = plan_for_variants(variants, request)
    expected = replay_plan(common, values)
    for name, topology in variants.items():
        result = replay_plan(replace(common, topology=topology), values)
        if result.values != expected.values or result.origins != expected.origins:
            raise RuntimeError(f"Replay differed on the {name} fabric")

    bounds = certify_variant_bounds(variants, request)
    validate_variant_bounds(variants, request, bounds)
    report = inspect_variant_topologies(variants)
    print(
        json.dumps(
            {
                "topologies": {
                    name: topology_document(topology)
                    for name, topology in variants.items()
                },
                "request": spec,
                "inputs": values,
                "nominal_rounds": len(nominal.rounds),
                "nominal_failure": nominal_failure,
                "common_rounds": len(common.rounds),
                "common_round_lower_bound": bounds.common.rounds,
                "verified_original_limits": {
                    name: asdict(stats)
                    for name, stats in validate_across_variants(
                        common, variants
                    ).items()
                },
                "shared_limits": [asdict(group) for group in report.group_limits],
                "values": expected.values,
                "origins": [
                    [[[slot.rank, slot.index] for slot in origin] for origin in row]
                    for row in expected.origins
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
