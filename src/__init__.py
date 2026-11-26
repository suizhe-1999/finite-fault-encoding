"""Core finite-fault encoding modules for neural implicit geological modelling."""

from .fault_encoding import (
    EllipticalSupportField,
    FaultLocalFrame,
    FiniteFaultEncoder,
    TrendResidualFaultField,
    build_fault_local_frame,
    smootherstep,
)
from .stratigraphic_model import (
    StratigraphicMLP,
    fit_fault_field,
    fit_stratigraphic_field,
)

__all__ = [
    "EllipticalSupportField",
    "FaultLocalFrame",
    "FiniteFaultEncoder",
    "StratigraphicMLP",
    "TrendResidualFaultField",
    "build_fault_local_frame",
    "fit_fault_field",
    "fit_stratigraphic_field",
    "smootherstep",
]
