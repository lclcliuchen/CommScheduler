# Licensed under the MIT License.

"""Compare two validated collective plans."""

from dataclasses import asdict

from .check import validate
from .model import Plan


def _stats(plan):
    values = asdict(validate(plan))
    peaks = values.pop("capacity_group_peaks")
    if peaks:
        values["capacity_group_peaks"] = dict(peaks)
    return values


def compare_plans(baseline, candidate):
    """Compare two validated plans by structure, rounds and resource usage.

    Both plans are validated before comparison. The report shows whether the
    topology, request, outputs and complete plan document match, plus the first
    differing round and the number of differing shared round positions.
    """
    if not isinstance(baseline, Plan) or not isinstance(candidate, Plan):
        raise TypeError("compare_plans requires Plan instances")
    baseline_stats = _stats(baseline)
    candidate_stats = _stats(candidate)
    baseline_rounds = baseline.rounds
    candidate_rounds = candidate.rounds
    shared = min(len(baseline_rounds), len(candidate_rounds))
    differing = [
        index
        for index in range(shared)
        if baseline_rounds[index] != candidate_rounds[index]
    ]
    if differing:
        first_difference = differing[0]
    elif len(baseline_rounds) != len(candidate_rounds):
        first_difference = shared
    else:
        first_difference = None
    return {
        "identical": baseline == candidate,
        "topology_changed": baseline.topology != candidate.topology,
        "request_changed": baseline.request != candidate.request,
        "outputs_changed": baseline.outputs != candidate.outputs,
        "rounds": {
            "baseline": len(baseline_rounds),
            "candidate": len(candidate_rounds),
            "changed": len(differing),
            "first_difference": first_difference,
        },
        "baseline": baseline_stats,
        "candidate": candidate_stats,
    }
