import unittest
from dataclasses import replace

from test_fused_reduction import replay_fused_xml

from msccl import (
    CapacityGroup,
    FusedReductionTrace,
    ReceiveReduce,
    Request,
    Slot,
    Topology,
    expand_fused_reduction,
    export_fused_reduction_xml,
    fused_reduction_document,
    read_fused_reduction,
    simulate,
    validate_fused_reduction,
)


def _half_duplex():
    return replace(
        Topology.preset("complete", 2),
        capacity_groups=(CapacityGroup("half-duplex", 1, ((0, 1), (1, 0))),),
    )


class FusedWireTraceTests(unittest.TestCase):
    def setUp(self):
        self.topology = _half_duplex()
        self.forward = ReceiveReduce(0, Slot(0, 0), Slot(1, 0), Slot(1, 1))
        self.backward = ReceiveReduce(0, Slot(1, 0), Slot(0, 0), Slot(0, 1), 1)
        self.trace = FusedReductionTrace(
            self.topology,
            Request("allreduce", 1),
            ((self.backward, self.forward),),
            ((1,), (1,)),
        )

    def test_half_duplex_exchange_keeps_step_scope_across_wire_rounds(self):
        original = fused_reduction_document(self.trace)
        self.assertEqual(original["steps"][0][0]["wire_round"], 1)
        self.assertNotIn("wire_round", original["steps"][0][1])
        restored = read_fused_reduction(original)
        self.assertEqual(restored, self.trace)
        stats = validate_fused_reduction(restored)
        self.assertEqual((stats.steps, stats.wire_rounds), (1, 2))
        self.assertEqual(dict(stats.capacity_group_peaks), {"half-duplex": 1})
        expanded = expand_fused_reduction(restored)
        self.assertEqual([len(operations) for operations in expanded.rounds], [1, 1, 2])
        self.assertEqual(expanded.rounds[0][0].source, self.forward.source)
        self.assertEqual(expanded.rounds[1][0].source, self.backward.source)
        self.assertEqual(simulate(expanded, ((7,), (11,))), ((18,), (18,)))
        native = export_fused_reduction_xml(restored)
        expected = ((18, frozenset(((0, 0), (1, 0)))),)
        self.assertEqual(replay_fused_xml(native, ((7,), (11,)), 1), (expected,) * 2)

    def test_wire_order_cannot_make_a_same_step_publication_visible(self):
        bad = replace(self.backward, source=self.forward.target)
        changed = replace(self.trace, steps=((self.forward, bad),))
        with self.assertRaisesRegex(ValueError, "step-start accumulators"):
            validate_fused_reduction(changed)

    def test_rejects_gaps_and_oversubscribed_wire_rounds(self):
        oversubscribed = replace(self.backward, wire_round=0)
        with self.assertRaisesRegex(ValueError, "wire round 0 exceeds capacity group"):
            validate_fused_reduction(
                replace(self.trace, steps=((self.forward, oversubscribed),))
            )
        gap = replace(self.backward, wire_round=10**9)
        with self.assertRaisesRegex(ValueError, "consecutive from zero"):
            validate_fused_reduction(replace(self.trace, steps=((self.forward, gap),)))


if __name__ == "__main__":
    unittest.main()
