"""Safe service adapters connecting FastAPI Phase 1 to existing backend modules.

Security & hygiene rules:
    - Never expose absolute filesystem paths or secrets in API responses.
    - Restrict dataset_ref resolution strictly inside approved data directories.
    - Never report ML as available unless both model artifact and metadata exist
      and pass structural validation.
    - Never modify FireSimulator, MultiAgentCoordinator, or datasets.
"""

from __future__ import annotations

import importlib.util
import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.intelligence.orchestrator import AutonomousIntelligenceOrchestrator
from backend.ml.inference import DEFAULT_METADATA_PATH, DEFAULT_MODEL_PATH, IgnitionProbabilitySidecar
from backend.simulation.config import CELL_SIZE_M, GRID_COLS, GRID_ROWS, TIMESTEP_MINUTES


WORKSPACE_ROOT: Path = Path(__file__).resolve().parents[2]
APPROVED_DATA_ROOT: Path = (WORKSPACE_ROOT / "data").resolve()
APPROVED_MAPPING_ROOT: Path = (WORKSPACE_ROOT / "backend" / "data").resolve()
DEFAULT_MODELS_DIR: Path = (WORKSPACE_ROOT / "models").resolve()
MODEL_ARTIFACT_NAME: str = "fire_spread_baseline_selected.joblib"
MODEL_METADATA_NAME: str = "fire_spread_baseline_metadata.json"

SUPPORTED_INPUT_FORMATS: List[str] = ["csv", "json", "jsonl", "geojson", "xlsx (if dependency installed)"]

AVAILABLE_STRATEGIES: List[str] = [
    "conventional_nearest",
    "predictive_interception",
    "predictive_interception_v2",
    "predictive_interception_v2_1",
    "predictive_interception_v2_2",
    "predictive_interception_v2_3",
    "predictive_interception_v2_4",
]


class SafeAPIError(Exception):
    """Domain exception carrying a safe, path-free error envelope."""

    def __init__(
        self,
        status_code: int,
        error_code: str,
        message: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.message = message
        self.details = details


def _resolve_within(root: Path, relative_ref: str, *, field_name: str) -> Path:
    """Resolve a relative reference strictly within an approved root directory."""
    if not relative_ref or relative_ref.startswith(("/", "\\")) or ":" in relative_ref:
        raise SafeAPIError(
            status_code=400,
            error_code="INVALID_REFERENCE",
            message=f"'{field_name}' must be a relative reference without absolute path prefixes.",
            details={"field": field_name},
        )
    candidate = (root / relative_ref).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise SafeAPIError(
            status_code=400,
            error_code="INVALID_REFERENCE",
            message=f"'{field_name}' resolves outside the approved directory.",
            details={"field": field_name},
        ) from exc
    if not candidate.exists() or not candidate.is_file():
        raise SafeAPIError(
            status_code=404,
            error_code="DATASET_NOT_FOUND",
            message=f"Requested resource for '{field_name}' was not found.",
            details={"field": field_name, "ref": relative_ref},
        )
    return candidate


def check_simulator_availability() -> Dict[str, Any]:
    """Check whether FireSimulator & MultiAgentCoordinator modules can be located."""
    sim_ok = importlib.util.find_spec("backend.simulation.fire_simulator") is not None
    ma_ok = importlib.util.find_spec("backend.simulation.multi_agent") is not None
    available = bool(sim_ok and ma_ok)
    return {
        "available": available,
        "status": "ready_offline" if available else "unavailable",
        "details": {
            "fire_simulator_module": sim_ok,
            "multi_agent_module": ma_ok,
            "grid": {
                "rows": GRID_ROWS,
                "cols": GRID_COLS,
                "cell_size_m": CELL_SIZE_M,
                "timestep_minutes": TIMESTEP_MINUTES,
            },
            "note": "Physics-informed CA simulation approximation (not validated on real wildfires).",
        },
    }


def check_intelligence_availability() -> Dict[str, Any]:
    """Check whether the autonomous intelligence orchestrator module is available."""
    ok = importlib.util.find_spec("backend.intelligence.orchestrator") is not None
    return {
        "available": ok,
        "status": "ready" if ok else "unavailable",
        "details": {
            "supported_formats": SUPPORTED_INPUT_FORMATS,
            "ml_training_enabled": False,
        },
    }


_SIDECAR_LOCK = threading.Lock()
_SIDECAR_CACHE: Dict[Tuple[str, int, int, int, int], IgnitionProbabilitySidecar] = {}


def get_ml_sidecar(models_dir: Path = DEFAULT_MODELS_DIR) -> IgnitionProbabilitySidecar:
    """Return a cached IgnitionProbabilitySidecar keyed by artifact/metadata fingerprint.

    Avoids repeated DLL load attempts in steady state while immediately detecting
    artifact/metadata changes (e.g. in tests or after model deployment).
    Never raises and never eagerly imports scikit-learn/joblib.
    """
    resolved_dir = models_dir.resolve()
    artifact_path = resolved_dir / MODEL_ARTIFACT_NAME
    metadata_path = resolved_dir / MODEL_METADATA_NAME
    a_stat = artifact_path.stat() if artifact_path.exists() and artifact_path.is_file() else None
    m_stat = metadata_path.stat() if metadata_path.exists() and metadata_path.is_file() else None
    cache_key = (
        str(resolved_dir),
        int(a_stat.st_mtime_ns) if a_stat else -1,
        int(a_stat.st_size) if a_stat else -1,
        int(m_stat.st_mtime_ns) if m_stat else -1,
        int(m_stat.st_size) if m_stat else -1,
    )
    with _SIDECAR_LOCK:
        cached = _SIDECAR_CACHE.get(cache_key)
        if cached is not None:
            return cached
        sidecar = IgnitionProbabilitySidecar(
            model_path=artifact_path if a_stat else (resolved_dir / DEFAULT_MODEL_PATH.name),
            metadata_path=metadata_path if m_stat else (resolved_dir / DEFAULT_METADATA_PATH.name),
        )
        # Keep cache bounded
        if len(_SIDECAR_CACHE) > 16:
            _SIDECAR_CACHE.clear()
        _SIDECAR_CACHE[cache_key] = sidecar
        return sidecar


def check_ml_availability(models_dir: Path = DEFAULT_MODELS_DIR) -> Dict[str, Any]:
    """Report ML availability strictly distinguishing artifact presence vs runtime loadability.

    `available` is True ONLY when IgnitionProbabilitySidecar actually loads the
    model artifact in the current Python runtime.
    """
    artifact_path = models_dir / MODEL_ARTIFACT_NAME
    metadata_path = models_dir / MODEL_METADATA_NAME
    if not artifact_path.exists() or not metadata_path.exists():
        return {
            "available": False,
            "status": "not_available",
            "details": {
                "artifact_present": False,
                "runtime_loadable": False,
                "reason": "no_validated_model_artifact_present",
                "is_synthetic": None,
                "validated_on_real_wildfires": False,
            },
        }
    try:
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError("Metadata JSON is not an object")
        required_keys = ("model_id", "feature_columns", "target_column", "is_synthetic")
        missing = [k for k in required_keys if k not in meta]
        if missing:
            raise ValueError(f"Missing metadata keys: {missing}")
        if artifact_path.stat().st_size <= 0:
            raise ValueError("Model artifact file is empty")
    except Exception:
        return {
            "available": False,
            "status": "invalid_artifact",
            "details": {
                "artifact_present": bool(artifact_path.exists()),
                "runtime_loadable": False,
                "reason": "model_metadata_or_artifact_validation_failed",
                "validated_on_real_wildfires": False,
            },
        }

    sidecar = get_ml_sidecar(models_dir)
    st = sidecar.ensure_loaded()
    if st.available:
        return {
            "available": True,
            "status": "ready",
            "details": {
                "artifact_present": True,
                "runtime_loadable": True,
                "model_id": st.model_id,
                "family": st.family,
                "is_synthetic": st.is_synthetic,
                "validated_on_real_wildfires": st.validated_on_real_wildfires,
                "feature_count": st.feature_count,
                "target_column": st.target_column,
                "reason": None,
                "note": "Model loaded in current runtime. Synthetic-data-trained; NOT validated on real wildfires.",
            },
        }

    return {
        "available": False,
        "status": "artifact_present_runtime_unavailable",
        "details": {
            "artifact_present": True,
            "runtime_loadable": False,
            "model_id": str(meta["model_id"]),
            "family": str(meta.get("family", "unknown")),
            "is_synthetic": bool(meta.get("is_synthetic", True)),
            "validated_on_real_wildfires": bool(meta.get("validated_on_real_wildfires", False)),
            "feature_count": len(meta.get("feature_columns", [])),
            "target_column": str(meta.get("target_column")),
            "reason": st.reason or "model_runtime_unavailable",
            "error_type": st.error_type,
            "note": (
                "Artifact exists on disk, but runtime model loading failed. "
                "Simulation continues safely in physics_only mode (p_ml=null)."
            ),
        },
    }


def run_intelligence_analysis(
    *,
    dataset_ref: str,
    data_source: str,
    schema_mapping_ref: Optional[str] = None,
    available_teams: Optional[int] = None,
    data_root: Path = APPROVED_DATA_ROOT,
    mapping_root: Path = APPROVED_MAPPING_ROOT,
    explicit_mapping_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute the existing AutonomousIntelligenceOrchestrator with safe path handling."""
    dataset_path = _resolve_within(data_root, dataset_ref, field_name="dataset_ref")
    mapping_path: Optional[Path] = explicit_mapping_path
    if mapping_path is None and schema_mapping_ref is not None:
        mapping_path = _resolve_within(
            mapping_root, schema_mapping_ref, field_name="schema_mapping_ref"
        )

    orchestrator = AutonomousIntelligenceOrchestrator()
    try:
        raw_report = orchestrator.run(
            input_path=dataset_path,
            data_source=data_source,
            schema_mapping_path=mapping_path,
            available_teams=available_teams,
            allow_ml_training=False,
            output_dir=None,
        )
    except ValueError as exc:
        raise SafeAPIError(
            status_code=400,
            error_code="ANALYSIS_INPUT_ERROR",
            message=str(exc),
            details={"dataset_ref": dataset_ref},
        ) from exc
    except Exception as exc:
        raise SafeAPIError(
            status_code=500,
            error_code="ANALYSIS_FAILED",
            message="Intelligence analysis failed while processing the requested dataset.",
            details={"dataset_ref": dataset_ref, "error_type": type(exc).__name__},
        ) from exc

    # Extract and sanitize strictly non-path structured fields matching orchestrator.run()
    summary = raw_report.get("dataset_summary", {})
    quality = raw_report.get("data_quality_findings", {})
    task = raw_report.get("identified_task", {})
    method = raw_report.get("model_or_method_selected", {})
    decisions = raw_report.get("decisions", {})
    schema_report = raw_report.get("detected_feature_mappings", {})
    inferred = schema_report.get("inferred_mappings", {}) if isinstance(schema_report, dict) else {}

    mappings_list = [
        {
            "canonical_field": k,
            "source_column": v.get("source_column"),
            "confidence": v.get("confidence"),
            "status": v.get("status"),
            "unit_warning": v.get("unit_warning"),
        }
        for k, v in sorted(inferred.items())
        if isinstance(v, dict)
    ]

    high_risk = decisions.get("high_risk_regions", []) if isinstance(decisions, dict) else []
    if not isinstance(high_risk, list):
        high_risk = []

    resource_alloc = decisions.get("resource_allocation", {}) if isinstance(decisions, dict) else {}
    if not isinstance(resource_alloc, dict):
        resource_alloc = {}

    actions = decisions.get("recommended_actions", []) if isinstance(decisions, dict) else []
    if not isinstance(actions, list):
        actions = []

    eval_metrics = raw_report.get("evaluation_metrics")
    if isinstance(eval_metrics, dict):
        evaluation_summary = {
            k: v for k, v in eval_metrics.items() if "path" not in k.lower()
        }
    else:
        evaluation_summary = None

    limitations = list(raw_report.get("limitations_and_uncertainty", []))
    warnings = list(quality.get("warnings", []))

    coord_issues = quality.get("coordinate_issues", {})
    if isinstance(coord_issues, dict):
        coord_issue_count = int(sum(int(v) for v in coord_issues.values() if isinstance(v, (int, float))))
    elif isinstance(coord_issues, list):
        coord_issue_count = len(coord_issues)
    else:
        coord_issue_count = int(coord_issues or 0)

    cols_missing = quality.get("columns_with_missing", {})
    missing_cols_count = len(cols_missing) if isinstance(cols_missing, (dict, list)) else int(cols_missing or 0)

    return {
        "status": "completed",
        "dataset_ref": dataset_ref,
        "data_source": data_source,
        "record_count": int(summary.get("num_records", 0)),
        "column_count": int(summary.get("num_columns", 0)),
        "file_type": str(summary.get("file_type", dataset_path.suffix.lstrip(".").lower())),
        "primary_task": task.get("primary_task"),
        "task_confidence": task.get("confidence"),
        "recommended_strategy": task.get("recommended_strategy"),
        "supervised_learning_possible": bool(task.get("supervised_learning_possible", False)),
        "target_label_confirmed": bool(task.get("target_label_confirmed", False)),
        "selected_method": method.get("selected_method") or method.get("method_name") if isinstance(method, dict) else None,
        "ml_training_executed": bool(method.get("ml_training_executed", False)) if isinstance(method, dict) else False,
        "quality_summary": {
            "missing_cells_total": int(quality.get("total_missing_cells", 0)),
            "missing_columns_count": missing_cols_count,
            "duplicate_rows": int(quality.get("duplicate_records", 0)),
            "invalid_coordinate_issues": coord_issue_count,
            "grid_simulation_ready": bool(quality.get("grid_simulation_ready", False)),
        },
        "detected_mappings": mappings_list,
        "target_ambiguities": list(task.get("target_ambiguities", [])),
        "risk_regions": high_risk,
        "resource_allocation": resource_alloc,
        "recommended_actions": [str(a) for a in actions],
        "evaluation_summary": evaluation_summary,
        "warnings": [str(w) for w in warnings],
        "limitations": [str(item) for item in limitations],
    }
