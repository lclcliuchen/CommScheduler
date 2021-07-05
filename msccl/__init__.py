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
from .frontier import ParetoFrontier, ParetoPoint, compile_pareto_frontier
from .hierarchy import RankGroup, compile_hierarchical_plan, read_hierarchy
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
from .planner import compile_plan
from .replication import expand_plan_instances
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
    "CustomRequest",
    "DType",
    "ImportedNvidiaTopology",
    "InputValue",
    "Link",
    "ParetoFrontier",
    "ParetoPoint",
    "Plan",
    "PlanStats",
    "RankGroup",
    "Reduce",
    "Request",
    "RuntimeCatalog",
    "RuntimeMessageResult",
    "RuntimeProgram",
    "RuntimeResult",
    "RuntimeStats",
    "ScheduleProgram",
    "Send",
    "Slot",
    "StockCollective",
    "Sum",
    "TensorSpec",
    "Topology",
    "Transfer",
    "compile_hierarchical_plan",
    "compile_pareto_frontier",
    "compile_plan",
    "compile_program",
    "compose_plans",
    "expand_plan_instances",
    "export_msccl_xml",
    "load_runtime_catalog",
    "parse_nvidia_smi_topology",
    "program_document",
    "read_hierarchy",
    "read_msccl_xml",
    "read_program",
    "simulate",
    "simulate_runtime_message",
    "simulate_runtime_program",
    "stock_request",
    "validate",
    "validate_runtime_program",
)
