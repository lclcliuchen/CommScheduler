# Licensed under the MIT License.

"""Keep a fabric timing profile bound to the same devices after reranking."""

import json
from pathlib import Path

from commscheduler import (
    compile_distributed_alltoall,
    estimate_plan_cost,
    read_fabric_layout,
    transplant_plan,
)
from commscheduler.fabric_performance import read_fabric_performance_profile


def main():
    source = Path(__file__).resolve().parent / "fabric-two-hosts"
    layout = json.loads((source / "layout.json").read_text(encoding="utf-8"))
    profile = json.loads((source / "performance.json").read_text(encoding="utf-8"))
    first = read_fabric_layout(layout, capture_directory=source)
    second = read_fabric_layout(
        dict(layout, hosts=layout["hosts"][::-1]), capture_directory=source
    )
    first_rates = read_fabric_performance_profile(first, profile)
    second_rates = read_fabric_performance_profile(second, profile)
    plan = compile_distributed_alltoall(first.topology, first.groups).plan
    second_ranks = {location: rank for rank, location in enumerate(second.locations)}
    renamed = transplant_plan(
        plan, second.topology, (second_ranks[location] for location in first.locations)
    )
    options = {"count": 1024, "element_bytes": 4}
    original_cost = estimate_plan_cost(plan, first_rates, **options)
    renamed_cost = estimate_plan_cost(renamed, second_rates, **options)
    print(
        json.dumps(
            {
                "before_ns": original_cost.duration_ns,
                "after_ns": renamed_cost.duration_ns,
                "wire_bytes": renamed_cost.wire_bytes,
                "rounds": len(renamed_cost.rounds),
                "rank_zero_before": first.locations[0].host,
                "rank_zero_after": second.locations[0].host,
            }
        )
    )


if __name__ == "__main__":
    main()
