import json
import os
import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path

import commscheduler

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class ExampleTests(unittest.TestCase):
    def run_example(self, name):
        env = os.environ.copy()
        module_directory = str(Path(commscheduler.__file__).resolve().parents[1])
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, (module_directory, env.get("PYTHONPATH")))
        )
        result = subprocess.run(
            [sys.executable, str(EXAMPLES / f"{name}.py")],
            capture_output=True,
            text=True,
            env=env,
            timeout=15,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_ring(self):
        self.assertEqual(
            self.run_example("author_ring"),
            {"rounds": 6, "outputs": [[10, 49, 131]] * 3},
        )

    def test_alternative_fabrics_share_an_optimal_scatter(self):
        result = self.run_example("plan_for_fabric_variants")
        self.assertEqual(result["nominal_rounds"], 1)
        self.assertIn("shared-uplink", result["nominal_failure"])
        self.assertEqual(result["common_rounds"], 4)
        self.assertEqual(result["common_round_lower_bound"], 4)
        self.assertEqual(result["values"], [[], [11, -7], [31, 23]])
        self.assertEqual(
            result["origins"], [[], [[[0, 0]], [[0, 1]]], [[[0, 2]], [[0, 3]]]]
        )
        self.assertEqual(
            set(result["verified_original_limits"]), {"normal", "maintenance"}
        )

    def test_custom_launch_parses_real_buffer_sizes_and_relay_scratch(self):
        report = self.run_example("check_a_custom_launch")
        self.assertEqual(report["count"], 4)
        self.assertEqual(report["message_bytes"], 16)
        self.assertEqual(report["received_values"], [17, -9, 21, -13])
        self.assertEqual(report["checked_origins"], 4)
        self.assertEqual(
            [row["send_allocation_bytes"] for row in report["by_rank"]], [4, 4, 16]
        )
        self.assertEqual(
            [row["receive_allocation_bytes"] for row in report["by_rank"]], [16, 4, 4]
        )
        self.assertEqual(
            [row["scratch_bytes"] for row in report["by_rank"]], [0, 16, 0]
        )
        self.assertEqual(
            [row["registered_scratch_bytes"] for row in report["by_rank"]], [0, 49, 0]
        )

    def test_inplace_launch_allocates_rank_local_shards_and_checks_the_tail(self):
        self.assertEqual(
            self.run_example("check_an_inplace_launch"),
            {
                "entry_point": "ncclAllGather",
                "message_bytes": 98_316,
                "grid_iterations": 2,
                "rank_send_offsets": [0, 32_772, 65_544],
                "rank_buffer_bytes": [98_316] * 3,
                "rank_scratch_bytes": [0] * 3,
                "checked_values_and_origins": 73_737,
            },
        )

    def test_typed_catalog_deployment_reserves_within_cap_and_replays_both_calls(self):
        observed = self.run_example("prepare_a_collective_catalog")
        self.assertEqual(observed["scratch_limit_per_rank"], 100)
        self.assertEqual(observed["registered_before"], [1_572_864, 524_288, 1_048_576])
        self.assertEqual(observed["registered_after"], [97, 32, 65])
        self.assertEqual(
            observed["calls"],
            [
                {
                    "entry": "control",
                    "protocol": "Simple",
                    "message_bytes": 16,
                    "rank_zero_buffers": [16, 16],
                    "rank_zero_scratch_bytes": 24,
                    "checked_values": 12,
                    "checked_contributors": 36,
                },
                {
                    "entry": "snapshot",
                    "protocol": "LL128",
                    "message_bytes": 512,
                    "rank_zero_buffers": [512],
                    "rank_zero_scratch_bytes": 0,
                    "checked_values": 384,
                    "checked_contributors": 1152,
                },
            ],
        )

    def test_exchange_profile_compares_grouping_and_tail_grid_traffic(self):
        result = self.run_example("profile_low_latency_exchange")
        self.assertEqual(result["checked_scalar_positions"], 96)
        reports = result["traffic"]
        self.assertEqual(
            [amount["message_bytes"] for amount in reports],
            [96, 98_304, 98_316, 196_620],
        )
        self.assertEqual(
            [amount["payload_bytes"] for amount in reports],
            [96, 98_304, 98_316, 196_620],
        )
        self.assertEqual(
            [amount["unit_proxy_steps"] for amount in reports],
            [[3, 3], [3, 3], [3, 3], [6, 6]],
        )
        self.assertEqual(
            [amount["grouped_proxy_steps"] for amount in reports],
            [[1, 1], [2, 2], [3, 3], [6, 6]],
        )
        self.assertEqual(reports[-1]["grid_iterations"], 2)
        self.assertEqual(reports[-1]["final_grid_bytes_per_chunk"], 2)

    def test_compact_low_latency_ring_replays_the_same_values_on_both_protocols(self):
        observation = self.run_example("compact_a_low_latency_ring")
        self.assertEqual(observation["values"], [17, -3, 23, 9, -13, 41])
        self.assertEqual(observation["checked_origins_per_protocol"], 18)
        for protocol in ("LL", "LL128"):
            self.assertEqual(
                observation["protocols"][protocol],
                {
                    "ordinary_blocks": [3] * 3,
                    "compact_blocks": [1] * 3,
                    "scratch_chunks": [0] * 3,
                },
            )

    @unittest.skipUnless(find_spec("z3"), "exact ring example requires z3-solver")
    def test_exact_ring_keeps_its_round_bound_and_one_block_per_rank(self):
        self.assertEqual(
            self.run_example("compact_an_exact_ring"),
            {
                "model_rounds": 6,
                "transfers": 24,
                "ordinary_blocks": [3] * 4,
                "compact_blocks": [1] * 4,
                "scratch_chunks": [0] * 4,
                "checked_origins": 32,
            },
        )

    @unittest.skipUnless(find_spec("z3"), "prefix fitting example requires z3-solver")
    def test_repair_fits_each_deadline_and_keeps_the_same_output(self):
        repairs = self.run_example("fit_repair_to_deadline")["repairs"]
        self.assertEqual([row["preserved_rounds"] for row in repairs], [0, 1, 2])
        self.assertEqual([row["repaired_rounds"] for row in repairs], [1, 2, 3])
        self.assertEqual([row["checked_values"] for row in repairs], [[17, -9]] * 3)
        self.assertEqual(
            [row["excluded_prefixes"] for row in repairs],
            [[[1, "round-budget"]], [[2, "round-budget"]], []],
        )

    def test_custom_sum_reports_the_writable_slot_and_checks_each_contributor(self):
        self.assertEqual(
            self.run_example("replay_a_mutable_custom_sum"),
            {
                "written_input_chunks": [[], [0]],
                "scratch_bytes": [0, 0],
                "values": [[], [40, 6]],
                "checked_contributors": 4,
            },
        )

    def test_grouped_exchange_relocation_preserves_payload_and_exposes_extra_steps(
        self,
    ):
        self.assertEqual(
            self.run_example("rerank_a_grouped_exchange"),
            {
                "source_to_target": [1, 2, 3, 0],
                "split_instructions": 4,
                "selective_split_instructions": 2,
                "payload_bytes": 160,
                "proxy_steps_before": 18,
                "proxy_steps_after": 20,
                "selective_proxy_steps_after": 19,
                "checked_scalar_positions": 32,
            },
        )

    def test_reranked_exchange_restores_sources_despite_finer_runtime_chunks(self):
        self.assertEqual(
            self.run_example("rerank_fabric_exchange"),
            {
                "source_to_target": [3, 4, 0, 1, 2],
                "target_rank_zero_input": [
                    204,
                    205,
                    206,
                    207,
                    208,
                    209,
                    200,
                    201,
                    202,
                    203,
                ],
                "runtime_loop_chunks": 10,
                "source_rank_zero_output": [
                    0,
                    1,
                    100,
                    101,
                    200,
                    201,
                    300,
                    301,
                    400,
                    401,
                ],
                "checked_origins": 50,
            },
        )

    def test_relocated_inplace_reduce_scatter_restores_original_shards(self):
        self.assertEqual(
            self.run_example("relocate_native_reduce_scatter"),
            {
                "source_to_target": [3, 4, 0, 1, 2],
                "protocol": "LL128",
                "channels": 2,
                "inplace": True,
                "source_rank_zero": [10000, 9965, 9930, 9895, 9860, 9825],
                "checked_values": 30,
                "checked_contributors": 150,
            },
        )

    def test_relocated_catalog_keeps_typed_dispatch_and_outputs(self):
        result = self.run_example("relocate_a_runtime_catalog")
        self.assertEqual(result["source_to_target"], [1, 2, 3, 0])
        self.assertEqual(
            result["split_instructions"], {"low-latency": 2, "fallback": 2}
        )
        self.assertEqual(result["checked_values_and_origins"], 160)
        self.assertEqual(
            [
                (call["dtype"], call["count"], call["selected"])
                for call in result["calls"]
            ],
            [
                ("int32", 1, "fallback"),
                ("int32", 2, "low-latency"),
                ("int32", 4, "fallback"),
                ("float32", 3, "fallback"),
            ],
        )

    def test_stock_registration_publishes_within_rank_memory_limits(self):
        self.assertEqual(
            self.run_example("publish_stock_runtime_config"),
            {
                "catalog_entries_in_registration_order": ["wide", "basic"],
                "initial_peak_bytes_by_rank": [128, 64],
                "registered_peak_bytes_by_rank": [64, 31],
                "calls": [
                    {"count": 4, "entry": "basic", "verified_outputs": 8},
                    {"count": 8, "entry": "wide", "verified_outputs": 16},
                    {"count": 9, "entry": "basic", "verified_outputs": 18},
                ],
            },
        )

    def test_named_fabric_cost_survives_host_reranking(self):
        self.assertEqual(
            self.run_example("cost_a_named_fabric"),
            {
                "before_ns": 57228,
                "after_ns": 57228,
                "wire_bytes": 139264,
                "rounds": 13,
                "rank_zero_before": "left-host",
                "rank_zero_after": "right-host",
            },
        )

    def test_stable_uuid_migration_restores_each_scalar_after_gpu_renumbering(self):
        self.assertEqual(
            self.run_example("move_plan_after_gpu_renumbering"),
            {
                "source_to_target": [1, 2, 0],
                "leader_ranks": [0, 1],
                "rounds": 1,
                "restored_values": [
                    [0, 1, 100, 101, 200, 201],
                    [2, 3, 102, 103, 202, 203],
                    [4, 5, 104, 105, 204, 205],
                ],
                "checked_origins": 18,
            },
        )

    @unittest.skipUnless(find_spec("z3"), "spare repair example requires z3-solver")
    def test_spare_repair_keeps_the_first_round_and_restores_the_old_root(self):
        self.assertEqual(
            self.run_example("replace_a_failed_gpu"),
            {
                "source_to_target": [3, 2, 1, 0],
                "broadcast_root": 3,
                "preserved_rounds": 1,
                "repaired_rounds": 3,
                "suffix_transfers": 4,
                "restored_values": [[11, -4, 37, -26]] * 4,
                "checked_origins": 16,
            },
        )

    def test_fused_reduce_scatter_accumulates_without_scratch(self):
        self.assertEqual(
            self.run_example("fused_reduce_scatter_without_scratch"),
            {
                "original_scratch_slots": [2] * 4,
                "output_accumulation_scratch_slots": [0] * 4,
                "values": [[60], [64], [68], [72]],
                "contributors_per_scalar": 4,
            },
        )

    def test_exchange_uses_captured_rank_order_and_shared_fabric(self):
        result = self.run_example("exchange_across_named_hosts")
        self.assertEqual(
            result["locations"],
            [
                ["left-host", "GPU2"],
                ["left-host", "GPU0"],
                ["right-host", "GPU7"],
                ["right-host", "GPU4"],
                ["right-host", "GPU1"],
            ],
        )
        self.assertEqual(result["rounds"], 13)
        self.assertEqual(result["group_peaks"], {"left-uplink": 1, "shared-fabric": 1})
        self.assertEqual(
            result["values"],
            [[100 * rank + peer for rank in range(5)] for peer in range(5)],
        )
        self.assertEqual(result["checked_output_origins"], 25)

    def test_visible_devices_exchange_preserves_rank_order_and_origins(self):
        result = self.run_example("exchange_on_visible_devices")
        self.assertEqual(
            result["locations"],
            [
                ["left-host", "GPU2"],
                ["left-host", "GPU0"],
                ["right-host", "GPU1"],
                ["right-host", "GPU7"],
            ],
        )
        self.assertEqual(result["group_peaks"], {"left-uplink": 1, "shared-fabric": 1})
        self.assertEqual(
            result["values"],
            [[100 * sender + peer for sender in range(4)] for peer in range(4)],
        )
        self.assertEqual(
            result["source_offsets"],
            [[[[sender, peer]] for sender in range(4)] for peer in range(4)],
        )

    def test_inplace_shards_recover_an_allreduce_in_the_original_buffers(self):
        self.assertEqual(
            self.run_example("replay_inplace_shards"),
            {
                "scatter_scratch_slots": [0] * 4,
                "gather_scratch_slots": [0] * 4,
                "rank_zero_buffer": list(range(600, 664, 4)),
                "checked_values": 64,
                "checked_contributors": 256,
            },
        )

    def test_numa_allreduce_only_sends_cross_node_data_between_the_selected_leaders(
        self,
    ):
        self.assertEqual(
            self.run_example("route_allreduce_by_numa"),
            {
                "rank_order": ["GPU7", "GPU8", "GPU0", "GPU5", "GPU2"],
                "leader_devices": ["GPU0", "GPU7"],
                "cross_numa_links": [[0, 2], [0, 2], [2, 0], [2, 0]],
                "rank_zero_result": [1000, 1005, 1010, 1015],
                "checked_values": 20,
                "checked_contributors": 100,
            },
        )

    def test_peer_report_example_places_direct_exchange_on_an_approved_relay(self):
        self.assertEqual(
            self.run_example("route_around_peer_access"),
            {
                "right_host_path": ["GPU7", "GPU4", "GPU1"],
                "rounds": 13,
                "shared_fabric_peak": 1,
                "rank_zero_output": [0, 100, 200, 300, 400],
                "checked_values": 25,
                "checked_origins": 25,
            },
        )

    @unittest.skipUnless(find_spec("z3"), "exact example requires z3-solver")
    def test_peer_repair_example_reuses_old_chunks_in_the_new_rank_order(self):
        self.assertEqual(
            self.run_example("repair_peer_exchange"),
            {
                "source_to_target": [1, 2, 0],
                "preserved_rounds": 1,
                "repaired_rounds": 3,
                "suffix_transfers": 3,
                "modeled_duration_ns": 316,
                "wire_bytes": 48,
                "restored_values": [[11, 12, 21, 22, 31, 32]] * 3,
                "checked_origins": 18,
            },
        )

    @unittest.skipUnless(find_spec("z3"), "exact example requires z3-solver")
    def test_hierarchical_allreduce_fits_scratch_budget(self):
        self.assertEqual(
            self.run_example("fit_hierarchical_scratch_budget"),
            {
                "greedy_scratch_slots": [9, 4, 9, 0],
                "bounded_scratch_slots": [8, 4, 8, 0],
                "values": [[16, 17, 18, 19]] * 4,
                "contributors_per_scalar": 4,
            },
        )

    def test_multiroot_gather(self):
        result = self.run_example("gather_with_padding")
        self.assertEqual(
            result["outputs"], [[11, 21, 31], [], [10, 12, 20, 22, 30, 32]]
        )
        self.assertEqual(
            result["origins"][2],
            [[[0, 0]], [[0, 2]], [[1, 0]], [[1, 2]], [[2, 0]], [[2, 2]]],
        )

    def test_broadcast_repair(self):
        self.assertEqual(
            self.run_example("repair_broadcast"),
            {
                "preserved_rounds": 2,
                "rounds": 5,
                "outputs": [[11, 13, 17, 19]] * 4,
                "checked_origins": 16,
            },
        )

    @unittest.skipUnless(find_spec("z3"), "common route proof requires z3-solver")
    def test_minimum_worst_fabric_route_replays_the_broadcast(self):
        self.assertEqual(
            self.run_example("choose_a_common_broadcast_route"),
            {
                "draft_worst_duration_ns": 116,
                "proven_worst_duration_ns": 46,
                "lower_bound_ns": 46,
                "by_variant_ns": {"maintenance": 46, "normal": 46},
                "last_hop_source": 3,
                "values": [[41, -17]] * 5,
                "checked_origins": 10,
            },
        )

    def test_broadcast_cost_selection(self):
        small, large = self.run_example("select_broadcast_route")
        self.assertEqual(
            (small["bytes"], small["route"], small["estimated_ns"]),
            (384, "shortcut", 1384),
        )
        self.assertEqual(
            (large["bytes"], large["route"], large["estimated_ns"]),
            (4800, "relay", 4800),
        )
        self.assertEqual(small["outputs"], [[29]] * 3)
        self.assertEqual(large["outputs"], [[29, 30, 31]] * 3)
        self.assertEqual(
            (small["checked_origins"], large["checked_origins"]), (288, 3600)
        )

    @unittest.skipUnless(find_spec("z3"), "exact example requires z3-solver")
    def test_distributed_alltoall(self):
        expected = [
            [100 * source + target for source in range(4)] for target in range(4)
        ]
        self.assertEqual(
            self.run_example("distribute_alltoall"), {"rounds": 5, "outputs": expected}
        )

    @unittest.skipUnless(find_spec("z3"), "exact example requires z3-solver")
    def test_host_fused_allreduce(self):
        self.assertEqual(
            self.run_example("fused_allreduce"),
            {"steps": 3, "fabric_transfers": 2, "outputs": [[29]] * 4},
        )

    @unittest.skipUnless(find_spec("z3"), "exact example requires z3-solver")
    def test_reserved_checkpoint(self):
        self.assertEqual(
            self.run_example("reserve_checkpoint"),
            {
                "rounds": 2,
                "reserved_jobs": ["checkpoint"],
                "outputs": [[31], [31], [31], [73, 31]],
            },
        )

    @unittest.skipUnless(find_spec("z3"), "exact example requires z3-solver")
    def test_periodic_broadcast_cadence(self):
        self.assertEqual(
            self.run_example("periodic_broadcast"),
            {
                "interval_at_three_rounds": 3,
                "chosen_interval": 2,
                "single_launch_latency": 4,
                "batch_rounds": 8,
                "outputs": [[7, 11, 13]] * 4,
            },
        )

    def test_runtime_uses_a_different_chunk_partition(self):
        self.assertEqual(
            self.run_example("verify_runtime_chunks"),
            {
                "reference_elements_per_chunk": 4,
                "runtime_elements_per_chunk": 2,
                "values": [[36, 45, 53, 63]] * 3,
                "contributors_per_scalar": 3,
            },
        )

    @unittest.skipUnless(find_spec("z3"), "exact example requires z3-solver")
    def test_routing_changes_the_periodic_broadcast_cadence(self):
        self.assertEqual(
            self.run_example("route_periodic_broadcast"),
            {
                "fixed_interval": 2,
                "joint_interval": 1,
                "fixed_batch_rounds": 6,
                "joint_batch_rounds": 4,
                "selected_relay": 2,
                "outputs": [[7, 11, 13]] * 4,
            },
        )

    def test_float_replay_reports_the_effect_of_datatype(self):
        self.assertEqual(
            self.run_example("replay_float_widths"),
            {
                "float32": {
                    "message_bytes": 8,
                    "values": [[16777216.0, 16777220.0]] * 2,
                },
                "float64": {
                    "message_bytes": 16,
                    "values": [[16777217.0, 16777219.0]] * 2,
                },
            },
        )

    def test_runtime_catalog_distinguishes_equal_width_datatypes(self):
        self.assertEqual(
            self.run_example("select_catalog_dtype"),
            {
                "float16": {
                    "entry": "float16",
                    "protocol": "LL128",
                    "message_bytes": 2,
                    "values": [[1.00390625], [1.00390625]],
                },
                "bfloat16": {
                    "entry": "bfloat16",
                    "protocol": "Simple",
                    "message_bytes": 2,
                    "values": [[1.0], [1.0]],
                },
            },
        )

    def test_binary_buffers_feed_replay_and_round_trip_in_a_different_byte_order(self):
        self.assertEqual(
            self.run_example("replay_rank_buffers"),
            {
                "input_byte_order": "big",
                "output_byte_order": "little",
                "rank_zero_bytes": "1200000011000000",
                "values": [[18, 17], [18, 17]],
            },
        )
