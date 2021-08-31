import unittest
from dataclasses import replace
from xml.etree import ElementTree

from test_fused_reduction import replay_fused_xml
from test_hierarchical_exact import shared_rails

from msccl import (
    CatalogQuery,
    FusedReductionTrace,
    ReceiveCopy,
    ReceiveReduce,
    Request,
    Slot,
    expand_fused_reduction,
    export_fused_reduction_xml,
    fused_reduction_document,
    read_fused_reduction,
    read_msccl_xml,
    simulate,
    simulate_runtime_message,
    validate_fused_reduction,
)


def _hosted_trace():
    topology, hosts = shared_rails()
    local = tuple(
        ReceiveReduce(0, Slot(rank ^ 1, 0), Slot(rank, 0), Slot(rank, 1))
        for rank in range(4)
    )
    exchange = (
        ReceiveReduce(0, Slot(2, 1), Slot(0, 1), Slot(0, 2)),
        ReceiveReduce(0, Slot(0, 1), Slot(2, 1), Slot(2, 2)),
    )
    result = (
        ReceiveCopy(0, Slot(0, 2), Slot(1, 2)),
        ReceiveCopy(0, Slot(2, 2), Slot(3, 2)),
    )
    return FusedReductionTrace(
        topology,
        Request("allreduce", 1),
        (local, exchange, result),
        ((2,),) * 4,
        hosts,
        2,
    )


class HostedFusedTraceTests(unittest.TestCase):
    def test_gateway_results_copy_without_double_addition(self):
        trace = _hosted_trace()
        document = fused_reduction_document(trace)
        self.assertEqual(document["steps"][2][0]["kind"], "copy")
        self.assertEqual(document["max_fabric_transfers"], 2)
        self.assertEqual(read_fused_reduction(document), trace)
        stats = validate_fused_reduction(trace)
        self.assertEqual(
            (stats.steps, stats.wire_rounds, stats.fabric_transfers), (3, 3, 2)
        )

        portable = expand_fused_reduction(trace)
        self.assertEqual(len(portable.rounds), 5)
        self.assertEqual(simulate(portable, ((2,), (3,), (5,), (7,))), ((17,),) * 4)
        xml = export_fused_reduction_xml(trace)
        root = ElementTree.fromstring(xml)
        self.assertEqual(len(root.findall(".//step[@type='rrc']")), 6)
        self.assertEqual(len(root.findall(".//step[@type='r']")), 2)
        values = ((2, 7), (3, 11), (5, 13), (7, 17))
        program = read_msccl_xml(xml)
        replay = simulate_runtime_message(
            program, CatalogQuery("allreduce", 4, 2, 4), values
        )
        self.assertEqual(replay.values, ((17, 48),) * 4)
        independent = replay_fused_xml(xml, values, 2)
        expected = tuple(
            (value, frozenset((rank, index) for rank in range(4)))
            for index, value in enumerate((17, 48))
        )
        self.assertEqual(independent, (expected,) * 4)

    def test_fabric_requires_complete_partial_sums_on_both_sides(self):
        trace = _hosted_trace()
        individual = ReceiveReduce(0, Slot(0, 0), Slot(2, 0), Slot(2, 1))
        with self.assertRaisesRegex(
            ValueError, "incomplete host sum across the fabric"
        ):
            validate_fused_reduction(replace(trace, steps=((individual,),)))

        first_host = trace.steps[0][:2]
        merge_into_partial = ReceiveReduce(0, Slot(0, 1), Slot(2, 0), Slot(2, 1))
        with self.assertRaisesRegex(ValueError, "combines incomplete host sums"):
            validate_fused_reduction(
                replace(trace, steps=(first_host, (merge_into_partial,)))
            )

    def test_copy_scope_and_fabric_transfer_bound_are_enforced(self):
        trace = _hosted_trace()
        partial = ReceiveCopy(0, Slot(0, 1), Slot(1, 2))
        with self.assertRaisesRegex(ValueError, "must copy a complete result"):
            validate_fused_reduction(replace(trace, steps=(trace.steps[0], (partial,))))
        with self.assertRaisesRegex(ValueError, "explicit host partition"):
            replace(trace, hosts=(), max_fabric_transfers=None)
        with self.assertRaisesRegex(ValueError, "exceeds its fabric transfer bound"):
            export_fused_reduction_xml(replace(trace, max_fabric_transfers=1))


if __name__ == "__main__":
    unittest.main()
