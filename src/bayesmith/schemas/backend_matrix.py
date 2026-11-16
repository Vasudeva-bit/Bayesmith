"""Schema for versioned backend capability matrices."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class BackendCapabilities(BaseModel):
    """Capabilities supported by a Bayesian optimization backend."""

    model_config = ConfigDict(extra="allow")

    continuous: bool = True
    stepped_integer: bool | str = True
    categorical: bool | str = True
    conditional: bool | str = True
    pre_eval_nonlinear_constraints: bool | str = True
    multi_objective: bool = False
    multi_fidelity: bool | str = False
    batch: bool = False
    ask_and_tell: bool = True
    storage_resume: bool | str = True
    custom_kernel: bool | str = False
    custom_acquisition: bool | str = False


class BackendMatrixEntry(BaseModel):
    """Capability specification file entry for a backend."""

    model_config = ConfigDict(extra="allow")

    backend: str
    capability_matrix_version: str = "1.0"
    tested_package: str | None = None
    maintenance_status: Literal["maintained", "archived", "unmaintained", "deprecated"] = "maintained"
    capabilities: BackendCapabilities = Field(default_factory=BackendCapabilities)
    limitations: list[str] = Field(default_factory=list)
    v1_status: str | None = None
