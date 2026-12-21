"""Safe multipart dataset upload, validation, and 64x64 grid materialization service.

Design & security guarantees:
    - Accepts ONLY .csv, .json, and .jsonl uploads up to 10 MB.
    - Never uses the client-supplied filename as a filesystem path.
    - Rejects path traversal attempts, null bytes, and absolute paths in filename.
    - Generates isolated server-side directories: data/uploads/{upload_id}/.
    - Reuses existing ingestion, profiling, schema inference, schema mapping,
      AutonomousIntelligenceOrchestrator, and StandardizedEnvironment modules.
    - Never fabricates, imputes, or invents missing environmental values.
    - Writes canonical environment.csv ONLY after strict 64x64 validation succeeds.
    - Never exposes local absolute filesystem paths in API responses.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.api.services import (
    APPROVED_DATA_ROOT,
    DEFAULT_MODELS_DIR,
    SafeAPIError,
    check_ml_availability,
    run_intelligence_analysis,
)
from backend.data.adapter import (
    REQUIRED_ENV_FIELDS,
    StandardizedEnvironment,
    compute_slope_deg,
)
from backend.data.schema_mapping import DatasetSchemaMapping, apply_schema_mapping
from backend.intelligence.ingestion import ingest_file
from backend.intelligence.schema_inference import infer_schema
from backend.simulation.config import CELL_SIZE_M, FuelType, GRID_COLS, GRID_ROWS, TIMESTEP_MINUTES


ALLOWED_UPLOAD_EXTENSIONS: Tuple[str, ...] = (".csv", ".json", ".jsonl")
MAX_UPLOAD_BYTES: int = 10 * 1024 * 1024  # 10 MB
UPLOADS_SUBDIR: str = "uploads"
UPLOAD_CHUNK_BYTES: int = 256 * 1024


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_upload_filename(raw_filename: Optional[str]) -> Tuple[str, str]:
    """Validate uploaded filename strictly against traversal and unsupported extensions.

    Returns ``(display_filename, normalized_extension)``.
    The returned display filename is strictly for metadata/UI display and is NEVER
    used to construct filesystem paths.
    """
    if not raw_filename or not raw_filename.strip():
        raise SafeAPIError(
            status_code=400,
            error_code="INVALID_UPLOAD_FILENAME",
            message="Uploaded file must include a non-empty filename.",
        )
    if "\x00" in raw_filename:
        raise SafeAPIError(
            status_code=400,
            error_code="INVALID_UPLOAD_FILENAME",
            message="Uploaded filename contains invalid null byte.",
        )
    cleaned = raw_filename.strip()
    if (
        "/" in cleaned
        or "\\" in cleaned
        or ":" in cleaned
        or ".." in cleaned
        or cleaned.startswith(".")
    ):
        raise SafeAPIError(
            status_code=400,
            error_code="INVALID_UPLOAD_FILENAME",
            message=(
                "Uploaded filename must be a plain basename without directory separators, "
                "drive prefixes, or path traversal segments."
            ),
        )
    ext = Path(cleaned).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise SafeAPIError(
            status_code=400,
            error_code="UNSUPPORTED_UPLOAD_FORMAT",
            message=(
                f"Unsupported file extension '{ext or '(none)'}'. "
                f"Allowed formats: {', '.join(ALLOWED_UPLOAD_EXTENSIONS)}."
            ),
            details={"allowed_extensions": list(ALLOWED_UPLOAD_EXTENSIONS)},
        )
    display_name = cleaned[:128]
    return display_name, ext


def parse_schema_mapping_json(raw_json: Optional[str]) -> Optional[DatasetSchemaMapping]:
    """Parse optional explicit schema_mapping JSON string into DatasetSchemaMapping."""
    if raw_json is None or not raw_json.strip():
        return None
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise SafeAPIError(
            status_code=400,
            error_code="INVALID_SCHEMA_MAPPING",
            message=f"schema_mapping is not valid JSON: {exc.msg}",
        ) from exc
    if not isinstance(parsed, dict):
        raise SafeAPIError(
            status_code=400,
            error_code="INVALID_SCHEMA_MAPPING",
            message="schema_mapping JSON must be an object.",
        )
    try:
        return DatasetSchemaMapping.from_dict(parsed)
    except (ValueError, TypeError, KeyError) as exc:
        raise SafeAPIError(
            status_code=400,
            error_code="INVALID_SCHEMA_MAPPING",
            message=f"Invalid schema_mapping configuration: {exc}",
        ) from exc


def _resolve_upload_dir(data_root: Path, upload_id: str) -> Path:
    uploads_root = (data_root / UPLOADS_SUBDIR).resolve()
    target = (uploads_root / upload_id).resolve()
    try:
        target.relative_to(uploads_root)
    except ValueError as exc:
        raise SafeAPIError(
            status_code=400,
            error_code="INVALID_REFERENCE",
            message="Resolved upload directory escapes approved uploads root.",
        ) from exc
    return target


def _prepare_and_validate_grid(
    raw_path: Path,
    *,
    upload_id: str,
    data_source: str,
    explicit_mapping: Optional[DatasetSchemaMapping],
) -> Tuple[Optional[StandardizedEnvironment], List[str], List[str], List[str]]:
    """Attempt strict conversion of uploaded raw dataset into a 64x64 StandardizedEnvironment.

    Returns ``(validated_env_or_None, missing_required_fields, validation_errors, warnings)``.
    Never fabricates or imputes missing environmental values.
    """
    missing_fields: List[str] = []
    errors: List[str] = []
    warnings: List[str] = []

    try:
        ingested = ingest_file(raw_path)
    except Exception as exc:
        return None, list(("row", "col", *REQUIRED_ENV_FIELDS)), [f"Failed to parse uploaded file ({type(exc).__name__}): {exc}"], []

    df = ingested.df.copy()
    if df.empty:
        return None, list(("row", "col", *REQUIRED_ENV_FIELDS)), ["Uploaded dataset contains 0 data rows."], []

    # 1. Apply explicit schema mapping first (renames, fuel_type_mapping, unit conversions)
    if explicit_mapping is not None and explicit_mapping.column_mapping:
        try:
            df, map_report = apply_schema_mapping(df, explicit_mapping)
            if map_report.get("unit_conversions_applied"):
                warnings.append(
                    f"Explicit unit conversions applied to: {', '.join(map_report['unit_conversions_applied'])}."
                )
        except Exception as exc:
            return None, [], [f"Explicit schema mapping failed: {exc}"], warnings

    # 2. Infer unambiguous high-confidence aliases for any still-missing canonical columns
    schema_report = infer_schema(df)
    high_conf = schema_report.get("high_confidence_mapping", {}) if isinstance(schema_report, dict) else {}
    rename_inferred: Dict[str, str] = {}
    required_check = ("row", "col", *REQUIRED_ENV_FIELDS)
    for canonical in required_check:
        if canonical not in df.columns:
            candidate = high_conf.get(canonical)
            if candidate and candidate in df.columns and candidate not in rename_inferred:
                # Guard against silently mapping two canonical names to the same column
                if canonical not in rename_inferred.values():
                    rename_inferred[candidate] = canonical
                    warnings.append(
                        f"Mapped column '{candidate}' -> '{canonical}' via high-confidence schema inference."
                    )
    if rename_inferred:
        df = df.rename(columns=rename_inferred)

    # 3. Check required columns (slope_deg may be derived from elevation_m via compute_slope_deg)
    can_derive_slope = "slope_deg" not in df.columns and "elevation_m" in df.columns
    for col in required_check:
        if col == "slope_deg" and can_derive_slope:
            continue
        if col not in df.columns:
            missing_fields.append(col)

    if missing_fields:
        errors.append(
            f"Missing required simulator column(s): {', '.join(missing_fields)}. "
            "Provide an explicit schema_mapping or upload a dataset containing these fields."
        )

    # 4. Validate row count & coordinate coverage explicitly for 64x64 grid
    expected_cells = GRID_ROWS * GRID_COLS
    if len(df) != expected_cells:
        errors.append(
            f"Expected exactly {expected_cells} rows for a {GRID_ROWS}x{GRID_COLS} grid, got {len(df)}."
        )

    coords_ok = False
    if "row" in df.columns and "col" in df.columns:
        try:
            r_num = pd.to_numeric(df["row"], errors="coerce").to_numpy(dtype=np.float64)
            c_num = pd.to_numeric(df["col"], errors="coerce").to_numpy(dtype=np.float64)
            if not (np.all(np.isfinite(r_num)) and np.all(np.isfinite(c_num))):
                errors.append("Coordinate columns 'row'/'col' contain NaN, non-numeric, or infinite values.")
            elif not (np.all(np.floor(r_num) == r_num) and np.all(np.floor(c_num) == c_num)):
                errors.append("Coordinate columns 'row'/'col' must contain integer values.")
            else:
                r_int = r_num.astype(np.int32)
                c_int = c_num.astype(np.int32)
                if np.any((r_int < 0) | (r_int >= GRID_ROWS)) or np.any((c_int < 0) | (c_int >= GRID_COLS)):
                    errors.append(
                        f"Coordinate values must stay strictly within row [0, {GRID_ROWS - 1}] and col [0, {GRID_COLS - 1}]."
                    )
                else:
                    dup_pairs = int(
                        pd.DataFrame({"row": r_int, "col": c_int}).duplicated(subset=["row", "col"]).sum()
                    )
                    if dup_pairs > 0:
                        errors.append(
                            f"Dataset contains {dup_pairs} duplicate (row, col) coordinate pair(s)."
                        )
                    elif len(df) == expected_cells:
                        coords_ok = True
                        df["row"] = r_int
                        df["col"] = c_int
        except Exception as exc:
            errors.append(f"Coordinate validation failed: {exc}")

    # 5. Validate numeric finiteness & fuel codes before attempting StandardizedEnvironment construction
    valid_fuel_codes = {int(ft) for ft in FuelType}
    for col in REQUIRED_ENV_FIELDS:
        if col not in df.columns:
            continue
        if col == "fuel_type":
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(vals)):
                errors.append("Column 'fuel_type' contains NaN or non-numeric values (provide fuel_type_mapping for strings).")
            elif not np.all(np.floor(vals) == vals):
                errors.append("Column 'fuel_type' must contain integer codes in {0, 1, 2, 3, 4}.")
            else:
                present = set(vals.astype(np.int32).tolist())
                unknown = sorted(present - valid_fuel_codes)
                if unknown:
                    errors.append(
                        f"Column 'fuel_type' contains invalid code(s) {unknown}; expected subset of {sorted(valid_fuel_codes)}."
                    )
        else:
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            bad_count = int(np.sum(~np.isfinite(vals)))
            if bad_count > 0:
                errors.append(f"Column '{col}' contains {bad_count} missing, non-numeric, or infinite value(s).")
            else:
                df[col] = vals

    if errors or missing_fields or not coords_ok:
        return None, missing_fields, errors, warnings

    # 6. Sort deterministically and derive slope_deg strictly via compute_slope_deg if absent
    df_sorted = df.sort_values(["row", "col"]).reset_index(drop=True)
    if can_derive_slope:
        elev_2d = df_sorted["elevation_m"].to_numpy(dtype=np.float64).reshape((GRID_ROWS, GRID_COLS))
        df_sorted["slope_deg"] = compute_slope_deg(elev_2d, CELL_SIZE_M).ravel()
        warnings.append(
            f"Derived 'slope_deg' from 'elevation_m' using existing compute_slope_deg(..., cell_size_m={CELL_SIZE_M})."
        )

    try:
        env = StandardizedEnvironment.from_dataframe(
            df_sorted,
            source_name=f"upload:{upload_id}",
            is_synthetic=(data_source == "synthetic"),
            grid_rows=GRID_ROWS,
            grid_cols=GRID_COLS,
            cell_size_m=CELL_SIZE_M,
            timestep_minutes=TIMESTEP_MINUTES,
            metadata={"upload_id": upload_id},
        )
    except ValueError as exc:
        return None, missing_fields, [str(exc)], warnings

    return env, [], [], warnings


async def process_uploaded_dataset(
    *,
    raw_filename: Optional[str],
    read_chunk: Any,
    data_source: str = "official",
    schema_mapping_json: Optional[str] = None,
    available_teams: Optional[int] = None,
    data_root: Path = APPROVED_DATA_ROOT,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> Dict[str, Any]:
    """Validate, persist, analyze, and optionally materialize a 64x64 uploaded dataset."""
    display_name, ext = validate_upload_filename(raw_filename)
    explicit_mapping = parse_schema_mapping_json(schema_mapping_json)

    if data_source not in ("synthetic", "official"):
        raise SafeAPIError(
            status_code=400,
            error_code="INVALID_DATA_SOURCE",
            message="data_source must be 'synthetic' or 'official'.",
        )

    # Read uploaded payload in bounded chunks to enforce 10 MB limit strictly
    chunks: List[bytes] = []
    total_bytes = 0
    while True:
        chunk = await read_chunk(UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > MAX_UPLOAD_BYTES:
            raise SafeAPIError(
                status_code=413,
                error_code="UPLOAD_TOO_LARGE",
                message=f"Uploaded file exceeds the maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
                details={"max_upload_bytes": MAX_UPLOAD_BYTES},
            )
        chunks.append(chunk)

    if total_bytes == 0:
        raise SafeAPIError(
            status_code=400,
            error_code="EMPTY_UPLOAD",
            message="Uploaded file is empty (0 bytes).",
        )

    payload_bytes = b"".join(chunks)
    try:
        payload_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise SafeAPIError(
            status_code=400,
            error_code="INVALID_ENCODING",
            message="Uploaded file must be valid UTF-8 text (.csv, .json, or .jsonl).",
        ) from exc

    upload_id = f"upl_{uuid.uuid4().hex[:12]}"
    upload_dir = _resolve_upload_dir(data_root, upload_id)
    upload_dir.mkdir(parents=True, exist_ok=False)

    raw_rel = f"{UPLOADS_SUBDIR}/{upload_id}/raw{ext}"
    raw_path = upload_dir / f"raw{ext}"
    raw_path.write_bytes(payload_bytes)

    mapping_path: Optional[Path] = None
    if explicit_mapping is not None:
        mapping_path = upload_dir / "schema_mapping.json"
        mapping_path.write_text(json.dumps(explicit_mapping.to_dict(), indent=2), encoding="utf-8")

    # Attempt strict 64x64 StandardizedEnvironment conversion first
    validated_env, missing_fields, val_errors, grid_warnings = _prepare_and_validate_grid(
        raw_path,
        upload_id=upload_id,
        data_source=data_source,
        explicit_mapping=explicit_mapping,
    )

    env_rel: Optional[str] = None
    grid_ready = False
    grid_shape: Optional[List[int]] = None
    if validated_env is not None:
        env_path = upload_dir / "environment.csv"
        validated_env.save_csv(env_path)
        env_rel = f"{UPLOADS_SUBDIR}/{upload_id}/environment.csv"
        grid_ready = True
        grid_shape = [int(validated_env.grid_rows), int(validated_env.grid_cols)]

    # Run existing AutonomousIntelligenceOrchestrator for schema/quality/task analysis
    analysis_dict: Optional[Dict[str, Any]] = None
    analysis_error: Optional[str] = None
    try:
        analysis_dict = run_intelligence_analysis(
            dataset_ref=raw_rel,
            data_source=data_source,
            schema_mapping_ref=None,
            available_teams=available_teams,
            data_root=data_root,
            mapping_root=upload_dir,
            explicit_mapping_path=mapping_path,
        )
    except SafeAPIError as exc:
        analysis_error = exc.message
    except Exception as exc:
        analysis_error = f"Analysis failed ({type(exc).__name__})."

    all_warnings = list(grid_warnings)
    if analysis_error:
        all_warnings.append(f"Intelligence analysis skipped: {analysis_error}")

    ml_status = check_ml_availability(models_dir=models_dir)
    ml_details = ml_status.get("details", {}) if isinstance(ml_status, dict) else {}
    ml_readiness = {
        "artifact_present": bool(ml_details.get("artifact_present", False)),
        "runtime_loadable": bool(ml_details.get("runtime_loadable", False)),
        "available": bool(ml_status.get("available", False)),
        "status": str(ml_status.get("status", "not_available")),
        "model_id": ml_details.get("model_id"),
        "reason": ml_details.get("reason"),
        "is_synthetic": ml_details.get("is_synthetic"),
        "validated_on_real_wildfires": False,
    }

    created_at = _utc_now_iso()
    record = {
        "upload_id": upload_id,
        "original_filename": display_name,
        "file_type": ext.lstrip("."),
        "size_bytes": int(total_bytes),
        "data_source": data_source,
        "dataset_ref": raw_rel,
        "environment_ref": env_rel,
        "grid_simulation_ready": grid_ready,
        "grid_shape": grid_shape,
        "missing_required_fields": missing_fields,
        "validation_errors": val_errors,
        "warnings": all_warnings,
        "created_at_utc": created_at,
    }
    (upload_dir / "metadata.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

    return {
        **record,
        "analysis": analysis_dict,
        "ml_readiness": ml_readiness,
    }


def list_available_datasets(*, data_root: Path = APPROVED_DATA_ROOT) -> Dict[str, Any]:
    """List built-in approved references and validated uploaded datasets."""
    builtins: List[Dict[str, Any]] = []
    for rel, sim_ready in (
        ("synthetic/environment.csv", True),
        ("synthetic/fire_training.csv", False),
    ):
        p = (data_root / rel).resolve()
        try:
            p.relative_to(data_root.resolve())
        except ValueError:
            continue
        if p.exists() and p.is_file():
            builtins.append(
                {
                    "dataset_ref": rel,
                    "environment_ref": rel if sim_ready else None,
                    "data_source": "synthetic",
                    "grid_simulation_ready": sim_ready,
                    "origin": "builtin",
                }
            )

    uploads: List[Dict[str, Any]] = []
    uploads_root = (data_root / UPLOADS_SUBDIR).resolve()
    if uploads_root.exists() and uploads_root.is_dir():
        for meta_file in sorted(uploads_root.glob("upl_*/metadata.json"), reverse=True):
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                if isinstance(meta, dict):
                    uploads.append({**meta, "origin": "uploaded"})
            except Exception:
                continue

    return {"builtins": builtins, "uploads": uploads}
