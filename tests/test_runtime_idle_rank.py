import unittest
from xml.etree import ElementTree as XML

from commscheduler import (
    CustomRequest,
    Link,
    RuntimeProtocol,
    Slot,
    Topology,
    compile_plan,
    export_commscheduler_xml,
    read_commscheduler_xml,
    verify_runtime_replay,
)


class NativeIdleRankTests(unittest.TestCase):
    def test_idle_ranks_retain_one_peerless_native_block_and_zero_instructions(self):
        request = CustomRequest((1, 0, 1, 0), ((), (), (), ((Slot(0, 0),),)))
        plan = compile_plan(Topology(4, (Link(0, 3),)), request)
        inputs = ((17,), (), (41,), ())
        for protocol in RuntimeProtocol:
            with self.subTest(protocol=protocol):
                xml = export_commscheduler_xml(plan, protocol=protocol)
                for gpu in XML.fromstring(xml)[1:3]:
                    self.assertEqual(len(gpu), 1)
                    self.assertEqual(
                        gpu[0].attrib,
                        {"id": "0", "send": "-1", "recv": "-1", "chan": "0"},
                    )
                    self.assertEqual(len(gpu[0]), 0)
                program = read_commscheduler_xml(xml)
                self.assertEqual(program.stats.threadblocks, (1, 1, 1, 1))
                self.assertEqual(program.stats.instructions, (1, 0, 0, 1))
                result = verify_runtime_replay(
                    plan, program, inputs, dtype="int32"
                ).runtime
                self.assertEqual(result.values, ((), (), (), (17,)))
                self.assertEqual(result.origins, ((), (), (), ((Slot(0, 0),),)))
