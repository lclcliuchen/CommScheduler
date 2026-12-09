# Licensed under the MIT License.

"""Find how many original repair rounds can fit each deadline."""

import json

from commscheduler import (
    CustomRequest,
    Link,
    Slot,
    Topology,
    compile_plan,
    export_commscheduler_xml,
    read_commscheduler_xml,
    replan_collective,
    verify_runtime_replay,
)


def main():
    original_topology = Topology(4, (Link(0, 1), Link(1, 2), Link(2, 3)))
    updated_topology = Topology(4, (Link(0, 1), Link(1, 2), Link(0, 3)))
    request = CustomRequest((1, 0, 0, 0), ((), (), (), ((Slot(0, 0),),)))
    original = compile_plan(original_topology, request)
    values = (17, -9)
    results = []
    for deadline in (1, 2, 3):
        fitted = replan_collective(
            original,
            updated_topology,
            exact_suffix=True,
            fit_prefix=True,
            max_rounds=deadline,
            max_extra_transfers=0,
        )
        program = read_commscheduler_xml(export_commscheduler_xml(fitted.plan))
        replay = verify_runtime_replay(
            fitted.plan,
            program,
            (values, (), (), ()),
            dtype="int32",
            elements_per_chunk=2,
        ).runtime
        if replay.values[3] != values or replay.origins[3] != (
            (Slot(0, 0),),
            (Slot(0, 1),),
        ):
            raise ValueError("a deadline-constrained repair changed the delivery")
        results.append(
            {
                "deadline": deadline,
                "preserved_rounds": fitted.preserved_rounds,
                "repaired_rounds": len(fitted.plan.rounds),
                "excluded_prefixes": fitted.prefix_fit.rejected,
                "checked_values": replay.values[3],
            }
        )
    print(json.dumps({"repairs": results}))


if __name__ == "__main__":
    main()
