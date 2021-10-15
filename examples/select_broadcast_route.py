# Licensed under the MIT License.

"""Select between a latency- and bandwidth-oriented broadcast plan."""

import json
from pathlib import Path

from msccl import read_performance_profile, select_plan_by_cost, simulate
from msccl.io import read_plan


def main():
    folder = Path(__file__).resolve().parent
    names = ("shortcut", "relay")
    plans = tuple(
        read_plan(json.loads((folder / f"performance-{name}.json").read_text()))
        for name in names
    )
    profile = read_performance_profile(
        json.loads((folder / "performance-broadcast-profile.json").read_text())
    )
    results = []
    for count in (96, 1200):
        chosen = select_plan_by_cost(plans, profile, count=count, element_bytes=4)
        if chosen.selected_index is None:
            raise RuntimeError("no broadcast plan supports the requested count")
        index = chosen.selected_index
        # Use one representative scalar per abstract chunk for the data check.
        samples = tuple(29 + chunk for chunk in range(chosen.plan.request.chunks))
        results.append(
            {
                "bytes": count * 4,
                "route": names[index],
                "estimated_ns": chosen.candidates[index].cost.duration_ns,
                "outputs": simulate(chosen.plan, (samples, (), ())),
            }
        )
    print(json.dumps(results))


if __name__ == "__main__":
    main()
