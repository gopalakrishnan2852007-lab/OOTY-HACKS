"""Pydantic schemas for the FIRELINE AI Phase 1 API."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ErrorResponse(BaseModel):
    """Standardized error envelope (never exposes local paths or stack traces)."""

    error_code: str
    message: str
    details: Optional[Dict[str, Any]] = None


class ComponentStatus(BaseModel):
    available: bool
    status: str
    details: Dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str = "fireline-ai-api"
    version: str = "0.1.0"
    simulator: ComponentStatus
    ml_model: ComponentStatus
    intelligence: ComponentStatus
    validated_on_real_wildfires: bool = False


class CapabilitiesResponse(BaseModel):
    service: str = "fireline-ai-api"
    version: str = "0.1.0"
    grid: Dict[str, Any]
    supported_input_formats: List[str]
    implemented_endpoints: List[Dict[str, str]]
    planned_endpoints: List[Dict[str, str]]
    available_simulation_strategies: List[str]
    ml_status: Dict[str, Any]
    limitations: List[str]


class AnalyzeRequest(BaseModel):
    """Structured input for POST /analyze."""

    model_config = ConfigDict(extra="forbid")

    dataset_ref: str = Field(
        ...,
        min_length=1,
        max_length=256,
        description="Logical dataset reference relative to the approved data directory (e.g., 'synthetic/environment.csv').",
    )
    data_source: Literal["synthetic", "official"] = Field(
        default="synthetic",
        description="Explicit provenance tag keeping synthetic and official datasets separate.",
    )
    schema_mapping_ref: Optional[str] = Field(
        default=None,
        max_length=256,
        description="Optional relative schema mapping filename inside the approved backend/data directory.",
    )
    available_teams: Optional[int] = Field(
        default=None,
        ge=0,
        le=1000,
        description="Optional non-negative firefighting team count for integer allocation estimates.",
    )

    @field_validator("dataset_ref", "schema_mapping_ref")
    @classmethod
    def _reject_unsafe_refs(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Reference must not be empty or whitespace.")
        if "\x00" in cleaned:
            raise ValueError("Reference must not contain null bytes.")
        if cleaned.startswith(("/", "\\")) or ":" in cleaned:
            raise ValueError("Absolute paths are not permitted; provide a relative dataset_ref.")
        parts = cleaned.replace("\\", "/").split("/")
        if any(part == ".." for part in parts):
            raise ValueError("Path traversal segments ('..') are not permitted.")
        return cleaned.replace("\\", "/")


class AnalyzeResponse(BaseModel):
    """Structured, path-redacted analysis response from POST /analyze."""

    status: Literal["completed"] = "completed"
    dataset_ref: str
    data_source: Literal["synthetic", "official"]
    record_count: int
    column_count: int
    file_type: str
    primary_task: Optional[str]
    task_confidence: Optional[float]
    recommended_strategy: Optional[str]
    supervised_learning_possible: bool
    target_label_confirmed: bool
    selected_method: Optional[str]
    ml_training_executed: bool = False
    quality_summary: Dict[str, Any]
    detected_mappings: List[Dict[str, Any]]
    target_ambiguities: List[Dict[str, Any]]
    risk_regions: List[Dict[str, Any]]
    resource_allocation: Dict[str, Any]
    recommended_actions: List[str]
    evaluation_summary: Optional[Dict[str, Any]] = None
    warnings: List[str]
    limitations: List[str]
    disclaimer: str = (
        "Advisory decision-support output only. Synthetic data results are NOT validated "
        "against real-world wildfires. No physical firefighting actions are executed."
    )


SimulationStrategyLiteral = Literal[
    "no_intervention",
    "conventional_nearest",
    "predictive_interception",
    "predictive_interception_v2",
    "predictive_interception_v2_1",
    "predictive_interception_v2_2",
    "predictive_interception_v2_3",
    "predictive_interception_v2_4",
]


class UnitSpec(BaseModel):
    """Configuration for a single firefighting unit."""

    model_config = ConfigDict(extra="forbid")

    unit_id: str = Field(..., min_length=1, max_length=64)
    row: int = Field(..., ge=0, lt=64)
    col: int = Field(..., ge=0, lt=64)
    speed_cells_per_step: float = Field(default=2.0, gt=0.0, le=20.0)
    suppression_capacity: int = Field(default=4, ge=1, le=100)
    cooldown_steps: int = Field(default=2, ge=0, le=50)
    operating_range_cells: float = Field(default=1.5, ge=0.5, le=10.0)


class SimulationRequest(BaseModel):
    """Structured input for POST /simulate (Phase 2)."""

    model_config = ConfigDict(extra="forbid")

    environment_ref: str = Field(
        default="synthetic/environment.csv",
        min_length=1,
        max_length=256,
        description="Relative CSV environment reference inside approved data directory.",
    )
    data_source: Literal["synthetic", "official"] = Field(default="synthetic")
    ignition_points: List[List[int]] = Field(
        ...,
        min_length=1,
        max_length=64,
        description="List of [row, col] ignition coordinates within 64x64 grid.",
    )
    initial_contained: List[List[int]] = Field(default_factory=list, max_length=512)
    units: List[UnitSpec] = Field(default_factory=list, max_length=64)
    strategy: SimulationStrategyLiteral = Field(default="conventional_nearest")
    num_steps: int = Field(default=18, ge=1, le=240)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    timeout_seconds: float = Field(default=30.0, ge=0.1, le=120.0)

    @field_validator("environment_ref")
    @classmethod
    def _reject_unsafe_env_ref(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or "\x00" in cleaned:
            raise ValueError("environment_ref must be a non-empty relative path.")
        if cleaned.startswith(("/", "\\")) or ":" in cleaned:
            raise ValueError("Absolute paths are not permitted for environment_ref.")
        parts = cleaned.replace("\\", "/").split("/")
        if any(part == ".." for part in parts):
            raise ValueError("Path traversal segments ('..') are not permitted.")
        return cleaned.replace("\\", "/")

    @field_validator("ignition_points", "initial_contained")
    @classmethod
    def _validate_coord_pairs(cls, value: List[List[int]]) -> List[List[int]]:
        for idx, pt in enumerate(value):
            if len(pt) != 2:
                raise ValueError(f"Coordinate at index {idx} must be [row, col].")
            r, c = pt
            if not (0 <= r < 64 and 0 <= c < 64):
                raise ValueError(f"Coordinate [{r}, {c}] is outside the 64x64 grid.")
        return value

    def model_post_init(self, __context: Any) -> None:
        if self.strategy != "no_intervention" and len(self.units) == 0:
            raise ValueError("At least one unit is required when strategy != 'no_intervention'.")
        ids = [u.unit_id for u in self.units]
        if len(ids) != len(set(ids)):
            raise ValueError("All unit_id values must be unique.")


class SimulationStatusResponse(BaseModel):
    simulation_id: str
    status: Literal["queued", "running", "completed", "failed", "timed_out"]
    strategy: str
    environment_ref: str
    data_source: str
    current_step: int
    total_steps: int
    progress_pct: float
    seed: int
    timeout_seconds: float
    created_at_utc: str
    started_at_utc: Optional[str] = None
    completed_at_utc: Optional[str] = None
    duration_ms: Optional[float] = None
    error: Optional[Dict[str, Any]] = None


class SimulationAcceptedResponse(SimulationStatusResponse):
    status_url: str
    result_url: str


class SimulationResultResponse(BaseModel):
    simulation_id: str
    status: Literal["completed"] = "completed"
    metadata: Dict[str, Any]
    final_grid_state: List[List[int]]
    final_state_encoding: str
    affected_area_ha: float
    containment_info: Dict[str, Any]
    unit_statistics: List[Dict[str, Any]]
    simulation_metrics: Dict[str, Any]
    step_count_executed: int
    heuristic_notes: List[str]
    disclaimer: str


class DatasetUploadResponse(BaseModel):
    """Structured response from POST /datasets/upload (path-redacted)."""

    upload_id: str
    original_filename: str
    file_type: str
    size_bytes: int
    data_source: Literal["synthetic", "official"]
    dataset_ref: str
    environment_ref: Optional[str] = None
    grid_simulation_ready: bool
    grid_shape: Optional[List[int]] = None
    missing_required_fields: List[str] = Field(default_factory=list)
    validation_errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    created_at_utc: str
    analysis: Optional[AnalyzeResponse] = None
    ml_readiness: Dict[str, Any] = Field(default_factory=dict)


class DatasetListResponse(BaseModel):
    """Listing of built-in approved datasets and uploaded datasets."""

    builtins: List[Dict[str, Any]] = Field(default_factory=list)
    uploads: List[Dict[str, Any]] = Field(default_factory=list)
