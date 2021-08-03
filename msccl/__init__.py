# Licensed under the MIT License.

"""Build and verify topology-aware collective plans offline."""

from .authoring import (
    DType,
    InputValue,
    ScheduleProgram,
    Send,
    Sum,
    TensorSpec,
    compile_program,
    program_document,
    read_program,
)
from .bounds import (
    CollectiveBounds,
    CutBound,
    PathBound,
    certify_bounds,
    validate_bounds,
)
from .catalog import (
    CatalogEntry,
    CatalogMatch,
    CatalogQuery,
    RuntimeCatalog,
    load_runtime_catalog,
)
from .check import PlanStats, simulate, validate
from .collectives import StockCollective, stock_request
from .composition import compose_plans
from .distributed import (
    DistributedAlltoall,
    DistributedRoute,
    compile_distributed_alltoall,
    distributed_alltoall_document,
    read_distributed_alltoall,
    validate_distributed_alltoall,
)
from .frontier import ParetoFrontier, ParetoPoint, compile_pareto_frontier
from .hierarchy import RankGroup, compile_hierarchical_plan, read_hierarchy
from .isomorphism import (
    TopologyMatch,
    find_topology_isomorphism,
    relabel_topology,
    transplant_plan,
)
from .message import RuntimeMessageResult, simulate_runtime_message
from .model import (
    CapacityGroup,
    Collective,
    CustomRequest,
    Link,
    Plan,
    Reduce,
    Request,
    Slot,
    Topology,
    Transfer,
)
from .padding import (
    PaddedLayout,
    PaddedPlan,
    pack_padded_inputs,
    pad_custom_plan,
    padded_layout_document,
    read_padded_layout,
    simulate_padded_message,
    unpack_padded_outputs,
)
from .performance import (
    CostSelection,
    GroupPerformance,
    LinkPerformance,
    PerformanceProfile,
    PlanCost,
    ReductionPerformance,
    estimate_plan_cost,
    read_performance_profile,
    select_plan_by_cost,
)
from .performance_exact import CostProof, CostSynthesis, synthesize_plan_by_cost
from .planner import compile_plan
from .replan import ReplanConflict, ReplanFailure, ReplanResult, replan_collective
from .replication import expand_plan_instances
from .runtime_protocol import RuntimeProtocol
from .runtime_reader import (
    RuntimeProgram,
    RuntimeResult,
    RuntimeStats,
    read_msccl_xml,
    simulate_runtime_program,
    validate_runtime_program,
)
from .runtime_xml import export_msccl_xml
from .topology_import import ImportedNvidiaTopology, parse_nvidia_smi_topology

__all__ = (
    "CapacityGroup",
    "CatalogEntry",
    "CatalogMatch",
    "CatalogQuery",
    "Collective",
    "CollectiveBounds",
    "CostProof",
    "CostSelection",
    "CostSynthesis",
    "CustomRequest",
    "CutBound",
    "DType",
    "DistributedAlltoall",
    "DistributedRoute",
    "GroupPerformance",
    "ImportedNvidiaTopology",
    "InputValue",
    "Link",
    "LinkPerformance",
    "PaddedLayout",
    "PaddedPlan",
    "ParetoFrontier",
    "ParetoPoint",
    "PathBound",
    "PerformanceProfile",
    "Plan",
    "PlanCost",
    "PlanStats",
    "RankGroup",
    "Reduce",
    "ReductionPerformance",
    "ReplanConflict",
    "ReplanFailure",
    "ReplanResult",
    "Request",
    "RuntimeCatalog",
    "RuntimeMessageResult",
    "RuntimeProgram",
    "RuntimeProtocol",
    "RuntimeResult",
    "RuntimeStats",
    "ScheduleProgram",
    "Send",
    "Slot",
    "StockCollective",
    "Sum",
    "TensorSpec",
    "Topology",
    "TopologyMatch",
    "Transfer",
    "certify_bounds",
    "compile_distributed_alltoall",
    "compile_hierarchical_plan",
    "compile_pareto_frontier",
    "compile_plan",
    "compile_program",
    "compose_plans",
    "distributed_alltoall_document",
    "estimate_plan_cost",
    "expand_plan_instances",
    "export_msccl_xml",
    "find_topology_isomorphism",
    "load_runtime_catalog",
    "pack_padded_inputs",
    "pad_custom_plan",
    "padded_layout_document",
    "parse_nvidia_smi_topology",
    "program_document",
    "read_distributed_alltoall",
    "read_hierarchy",
    "read_msccl_xml",
    "read_padded_layout",
    "read_performance_profile",
    "read_program",
    "relabel_topology",
    "replan_collective",
    "select_plan_by_cost",
    "simulate",
    "simulate_padded_message",
    "simulate_runtime_message",
    "simulate_runtime_program",
    "stock_request",
    "synthesize_plan_by_cost",
    "transplant_plan",
    "unpack_padded_outputs",
    "validate",
    "validate_bounds",
    "validate_distributed_alltoall",
    "validate_runtime_program",
)
