# Licensed under the MIT License.

"""Select between a latency- and bandwidth-oriented broadcast plan."""

import json
from pathlib import Path

from commscheduler import Slot, read_performance_profile, replay_plan, select_plan_by_cost
from commscheduler.io import read_plan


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
        width = count // chosen.plan.request.chunks
        values = tuple(29 + index // width - index % width for index in range(count))
        observed = replay_plan(
            chosen.plan, (values, (), ()), elements_per_chunk=width, dtype="int32"
        )
        origins = tuple((Slot(0, index),) for index in range(count))
        if observed.values != (values,) * 3 or observed.origins != (origins,) * 3:
            raise ValueError(
                "selected broadcast did not deliver its full input message"
            )
        results.append(
            {
                "bytes": count * 4,
                "route": names[index],
                "estimated_ns": chosen.candidates[index].cost.duration_ns,
                "outputs": tuple(row[::width] for row in observed.values),
                "checked_origins": sum(map(len, observed.origins)),
            }
        )
    print(json.dumps(results))


if __name__ == "__main__":
    main()
