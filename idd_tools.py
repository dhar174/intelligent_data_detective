"""
idd_tools.py - Canonical Tool Error Handling, Validation, and Artifact Security.

Part of Checkpoint 2 (CP2) under Issue #140 and Issue #158.
Authoritative source for structured tool errors, signature-aware @handle_tool_errors,
canonical validate_dataframe_exists, and PR #149 artifact path containment.
"""

from __future__ import annotations

import functools
import inspect
import logging
import os
import re
import tempfile
from pathlib import Path as PathlibPath
from typing import Any, Callable, Optional, Sequence, Union

import pandas as pd

from idd_registry import get_global_registry
from idd_state import DataVisualization

logger = logging.getLogger(__name__)

# RFC-compliant URI scheme detection: ^[A-Za-z][A-Za-z0-9+.-]*:
_URI_SCHEME_PATTERN = re.compile(r"^([A-Za-z][A-Za-z0-9+.-]*):")
# Windows drive-letter path pattern: ^[A-Za-z]:[/\\]
_WINDOWS_DRIVE_PATTERN = re.compile(r"^[A-Za-z]:[/\\]")

# Default working directory fallback
_DEFAULT_WORKING_DIR = PathlibPath(tempfile.mkdtemp(prefix="idd_tools_"))
WORKING_DIRECTORY = PathlibPath(
    os.environ.get("IDD_WORKING_DIR", str(_DEFAULT_WORKING_DIR))
)


# ---------------------------------------------------------------------------
# Structured Tool Error Response Contract
# ---------------------------------------------------------------------------


def _tool_error(
    operation: str,
    reason: str,
    action: str,
) -> dict[str, str]:
    """Return the standardized 4-field user-safe error response used by data tools."""
    return {
        "status": "error",
        "operation": operation,
        "reason": reason,
        "action": action,
    }


def _tool_failure(
    operation: str,
    action: str,
    exc: Exception | None = None,
) -> dict[str, str]:
    """Log diagnostic details locally while keeping unexpected failure messages user-safe."""
    if exc is not None:
        logger.exception("%s failed: %s", operation, exc)
    return _tool_error(
        operation,
        "An unexpected data-processing failure occurred.",
        action,
    )


# ---------------------------------------------------------------------------
# Canonical DataFrame Validation
# ---------------------------------------------------------------------------


def validate_dataframe_exists(df_id: str) -> bool:
    """Validate the existence and non-empty status of a DataFrame in the registry.

    Delegates to the authoritative registry loader get_dataframe(load_if_not_exists=True),
    properly supporting all registered source formats (.csv, .pkl, .parquet, .json)
    across cache evictions without hardcoding pandas file readers or modifying
    source provenance.

    Args:
        df_id: The ID of the DataFrame to validate.

    Returns:
        bool: True if DataFrame exists and is valid (non-empty), False otherwise.
    """
    if not isinstance(df_id, str) or not df_id.strip():
        return False
    try:
        registry = get_global_registry()
        df = registry.get_dataframe(df_id, load_if_not_exists=True)
        return df is not None and not df.empty
    except Exception:
        return False


def _validate_dataframe_for_tool(
    operation: str, df_id: Any
) -> Optional[dict[str, str]]:
    """Validate DataFrame existence in registry strictly for tool execution.

    Distinguishes genuine validation failures (missing/empty DataFrame, invalid ID)
    from unexpected infrastructure/registry exceptions (e.g. RuntimeError).
    Genuine validation failures return a structured _tool_error dictionary.
    Unexpected infrastructure exceptions propagate to caller so they can be
    sanitized and logged via _tool_failure.
    """
    if not isinstance(df_id, str) or not df_id.strip():
        return _tool_error(
            operation,
            "DataFrame ID must be a non-empty string.",
            "Provide the ID of a registered, non-empty DataFrame.",
        )
    registry = get_global_registry()
    df = registry.get_dataframe(df_id, load_if_not_exists=True)
    if df is None or df.empty:
        return _tool_error(
            operation,
            f"DataFrame '{df_id}' was not found or is empty.",
            "Provide the ID of a registered, non-empty DataFrame.",
        )
    return None


# ---------------------------------------------------------------------------
# Signature-Aware @handle_tool_errors Decorator
# ---------------------------------------------------------------------------


def handle_tool_errors(func: Callable[..., Any]) -> Callable[..., Any]:
    """Decorator for consistent error handling and DataFrame validation across tool functions.

    Features:
    - Signature-aware argument binding using inspect.signature.
    - Accurately binds declared 'df_id' parameter regardless of positional or keyword order.
    - Extracts .df_id attribute from bound parameter objects.
    - Validates non-None defaulted df_id values; optional None bypasses validation.
    - Entire execution path (binding, extraction, validation, invocation) within exception boundary.
    - Emits structured error dictionary for argument binding mismatches.
    - Preserves function name, docstring, annotations, and inspectable signature.
    - Standardizes known exceptions (FileNotFoundError, KeyError, ValueError, pandas errors).
    - Sanitizes unexpected exceptions via _tool_failure with local diagnostic logging.
    """
    try:
        func_signature = inspect.signature(func)
    except (TypeError, ValueError):
        func_signature = None

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            # 1. Signature-aware argument binding
            bound_args = None
            if func_signature is not None:
                try:
                    bound_args = func_signature.bind(*args, **kwargs)
                    bound_args.apply_defaults()
                except TypeError as exc:
                    return _tool_error(
                        func.__name__,
                        f"Invalid arguments: {exc}",
                        "Check the operation parameters and try again.",
                    )

            # 2. Signature-aware df_id extraction
            df_id = None
            df_id_supplied = False

            if bound_args is not None and "df_id" in bound_args.arguments:
                val = bound_args.arguments["df_id"]
                param = func_signature.parameters.get("df_id")
                # Optional df_id with default None: if explicitly passed None, treat as no df_id supplied
                if (
                    param is not None
                    and param.default is not inspect.Parameter.empty
                    and param.default is None
                    and val is None
                ):
                    df_id_supplied = False
                else:
                    df_id = val
                    df_id_supplied = True
            elif "df_id" in kwargs:
                df_id = kwargs["df_id"]
                df_id_supplied = True
            else:
                # Check for parameter object containing .df_id
                target_obj = None
                if args:
                    target_obj = args[0]
                elif bound_args is not None:
                    for arg_val in bound_args.arguments.values():
                        target_obj = arg_val
                        break

                if target_obj is not None:
                    # In Python, hasattr(o, name) can propagate non-AttributeError exceptions
                    # from descriptor/property getters. Since wrapper is enclosed in a try/except,
                    # any unexpected exception will be safely caught and sanitized by _tool_failure.
                    if hasattr(target_obj, "df_id"):
                        df_id = getattr(target_obj, "df_id")
                        df_id_supplied = True

            # 3. Validate DataFrame for declared or supplied df_id
            if df_id_supplied:
                validation_err = _validate_dataframe_for_tool(func.__name__, df_id)
                if validation_err is not None:
                    return validation_err

            # 4. Invoke wrapped function with standardized error handling
            return func(*args, **kwargs)

        except FileNotFoundError:
            return _tool_error(
                func.__name__,
                "The dataset or required file could not be found.",
                "Check the DataFrame ID and registered source path.",
            )
        except KeyError:
            return _tool_error(
                func.__name__,
                "A requested column or key does not exist.",
                "Check the available column names and try again.",
            )
        except pd.errors.EmptyDataError:
            return _tool_error(
                func.__name__,
                "The dataset contains no rows.",
                "Provide a non-empty DataFrame.",
            )
        except pd.errors.ParserError:
            return _tool_error(
                func.__name__,
                "The dataset could not be parsed.",
                "Check the source file format and reload the dataset.",
            )
        except pd.errors.DtypeWarning:
            return _tool_error(
                func.__name__,
                "The data types are incompatible with this operation.",
                "Use a column with a compatible data type.",
            )
        except ValueError:
            return _tool_error(
                func.__name__,
                "One or more inputs are invalid.",
                "Check the operation parameters and try again.",
            )
        except Exception as exc:
            return _tool_failure(
                func.__name__,
                "Retry the operation; if it continues, check the dataset and logs.",
                exc=exc,
            )

    return wrapper


@handle_tool_errors
def render_count_bar(
    df_id: str,
    column: str,
    *,
    runtime: Any,
    order: list[str] | tuple[str, ...] | None = None,
    show_counts: bool = True,
    title: Optional[str] = None,
    x_label: Optional[str] = None,
    y_label: str = "Count",
) -> dict[str, Any]:
    """Render observed text-category frequencies into the owning run's PNG directory."""
    if not validate_dataframe_exists(df_id):
        raise ValueError("Expected a nonempty registered frame")
    from uuid import uuid4

    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    def invalid(reason: str) -> dict[str, str]:
        return _tool_error("render_count_bar", reason, "Check the column, order and labels.")

    def label_ok(value: Any, limit: int) -> bool:
        return (
            isinstance(value, str) and 0 < len(value) <= limit
            and value.isprintable() and value == value.strip()
        )

    if not getattr(runtime, "artifacts_dir", None):
        return invalid("A current artifact directory is required.")
    frame = get_global_registry().get_dataframe(df_id)
    if column not in frame or not isinstance(frame[column], pd.Series):
        return invalid("Choose one existing, unambiguous category column.")
    values = frame[column]
    if not all(label_ok(value, 40) for value in values):
        return invalid("Use nonmissing text categories of 1 to 40 printable characters.")
    frequencies = values.value_counts()
    observed = frequencies[frequencies > 0].to_dict()
    if not 1 <= len(observed) <= 20:
        return invalid("Choose a column with 1 to 20 observed categories.")
    if order is None:
        labels = sorted(observed)
    elif (
        not isinstance(order, (list, tuple))
        or len(order) != len(observed)
        or not all(isinstance(label, str) for label in order)
        or set(order) != set(observed)
    ):
        return invalid("Order must include every observed category exactly once.")
    else:
        labels = list(order)
    title = f"Counts by {column}" if title is None else title
    x_label = column if x_label is None else x_label
    if not all(label_ok(text, 80) for text in (title, x_label, y_label)):
        return invalid("Use short, single-line display labels.")
    counts = [int(observed[label]) for label in labels]
    fig = Figure(figsize=(max(7, len(labels) * 0.62), 5), layout="constrained")
    ax = fig.subplots()
    positions = range(len(labels))
    bars = ax.bar(positions, counts, color="#27678b", width=0.68)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce4eb", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(0, max(counts) * 1.16)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    plain = {"parse_math": False, "usetex": False}
    rotate = len(labels) > 8 or max(map(len, labels)) > 10
    ax.set_xticks(positions, labels, rotation=45 if rotate else 0,
                  ha="right" if rotate else "center", **plain)
    ax.set_xlabel(x_label, **plain)
    ax.set_ylabel(y_label, **plain)
    ax.set_title(title, pad=12, **plain)
    if show_counts:
        ax.bar_label(bars, labels=[str(n) for n in counts], padding=4)
    path = _resolve_artifact_path(
        f"count_bar__{uuid4().hex}.png",
        config={"configurable": {"runtime": runtime}},
        subdir="visualizations",
    )
    fig.savefig(path, format="png", dpi=144, bbox_inches="tight")
    return {
        "image_path": str(path), "plot_type": "bar", "dataframe_id": df_id,
        "columns": [column], "categories": labels, "counts": counts,
        "title": title, "x_label": x_label, "y_label": y_label,
        "show_counts": show_counts,
    }


# ---------------------------------------------------------------------------
# Artifact Path Resolution & PR #149 Security Containment
# ---------------------------------------------------------------------------


def _is_subpath(path: PathlibPath, parent: PathlibPath) -> bool:
    """Return True if path resolves strictly within parent directory."""
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except (ValueError, Exception):
        return False


def _get_artifacts_base(
    config: Optional[Any] = None, *, create: bool = False
) -> PathlibPath:
    """Resolve artifacts root following strict precedence.

    Resolution order:
    1. config.configurable.runtime.artifacts_dir (RunnableConfig or dict)
    2. Global RUNTIME.artifacts_dir (if defined in sys.modules["__main__"])
    3. os.environ["IDD_ARTIFACTS_DIR"] (if set and non-empty)
    4. WORKING_DIRECTORY / "artifacts" fallback
    """
    # 1. Configurable runtime.artifacts_dir
    try:
        cfg = getattr(config, "configurable", None)
        if cfg is None and isinstance(config, dict):
            cfg = config.get("configurable", {})
        if isinstance(cfg, dict):
            runtime = cfg.get("runtime")
        else:
            runtime = getattr(cfg, "runtime", None)

        if runtime is not None:
            art_dir = getattr(runtime, "artifacts_dir", None)
            if art_dir is None and isinstance(runtime, dict):
                art_dir = runtime.get("artifacts_dir")
            if art_dir:
                base = PathlibPath(art_dir).resolve()
                if create:
                    base.mkdir(parents=True, exist_ok=True)
                return base
    except Exception:
        pass

    # 2. Global RUNTIME object
    try:
        import sys

        main_mod = sys.modules.get("__main__")
        rt = getattr(main_mod, "RUNTIME", None)
        if rt is not None and getattr(rt, "artifacts_dir", None):
            base = PathlibPath(rt.artifacts_dir).resolve()
            if create:
                base.mkdir(parents=True, exist_ok=True)
            return base
    except Exception:
        pass

    # 3. Environment variable override
    env_artifacts = os.environ.get("IDD_ARTIFACTS_DIR")
    if env_artifacts and env_artifacts.strip():
        base = PathlibPath(env_artifacts.strip()).resolve()
        if create:
            base.mkdir(parents=True, exist_ok=True)
        return base

    # 4. Working directory fallback (aligned with notebook __main__.WORKING_DIRECTORY)
    wd = WORKING_DIRECTORY
    if PathlibPath(wd) == _DEFAULT_WORKING_DIR:
        try:
            import sys

            main_mod = sys.modules.get("__main__")
            main_wd = getattr(main_mod, "WORKING_DIRECTORY", None)
            if main_wd:
                wd = PathlibPath(main_wd)
        except Exception:
            pass
    base = (PathlibPath(wd) / "artifacts").resolve()
    if create:
        base.mkdir(parents=True, exist_ok=True)
    return base


def _is_uri_scheme(path_str: str) -> bool:
    """Return True if path_str begins with an RFC-compliant URI scheme or is an

    ambiguous single-character URI / drive-relative path.
    Only unambiguous absolute Windows drive paths (^[A-Za-z]:[/\\]) are exempted.
    """
    if not path_str or not isinstance(path_str, str):
        return False
    s = path_str.strip()
    if not s:
        return False
    if "://" in s:
        return True
    if s.lower().startswith("data:"):
        return True
    match = _URI_SCHEME_PATTERN.match(s)
    if match:
        scheme = match.group(1)
        if len(scheme) == 1:
            rest = s[2:]
            if rest.startswith(("\\", "/")):
                return False
            return True
        return True
    return False


def _resolve_artifact_path(
    file_name: str,
    config: Optional[Any] = None,
    subdir: Optional[str] = None,
    create_parents: bool = True,
) -> PathlibPath:
    """Resolve and validate a file path strictly within the artifacts directory.

    Guarantees:
    - Path traversal attacks (../) and absolute path escapes raise ValueError.
    - Symlink escapes raise ValueError.
    - URI schemes (javascript:, data:, file:, etc.) raise ValueError.
    - Subdirectory escapes raise ValueError.
    - Targeting the artifacts root directory directly raises ValueError.
    - Directories are created ONLY after successful validation (never on rejected paths).

    Args:
        file_name: Target relative or absolute file name.
        config: Optional RunnableConfig or configuration dict.
        subdir: Optional subdirectory under artifacts root.
        create_parents: Whether to create parent directories if valid.

    Returns:
        PathlibPath: Validated resolved path within authorized root.

    Raises:
        ValueError: If file_name is invalid or path escapes authorized root.
    """
    if not file_name or not isinstance(file_name, str) or not file_name.strip():
        raise ValueError("file_name must be a non-empty string.")

    fn_stripped = file_name.strip()
    if _is_uri_scheme(fn_stripped):
        raise ValueError(
            f"Refusing to resolve URI scheme as artifact path: {file_name}"
        )
    if os.name != "nt" and (
        _WINDOWS_DRIVE_PATTERN.match(fn_stripped) or fn_stripped.startswith(r"\\")
    ):
        raise ValueError(f"Refusing to access path outside artifacts root: {file_name}")

    base = _get_artifacts_base(config, create=False)
    if subdir:
        if not isinstance(subdir, str) or not subdir.strip():
            raise ValueError("subdir must be a non-empty string.")
        candidate_base = (base / subdir).resolve()
        if not _is_subpath(candidate_base, base):
            raise ValueError(f"Subdirectory escapes artifacts root: {subdir}")
        base = candidate_base

    candidate = PathlibPath(file_name)
    path = (
        (base / candidate).resolve()
        if not candidate.is_absolute()
        else candidate.resolve()
    )

    if not _is_subpath(path, base):
        raise ValueError(f"Refusing to access path outside artifacts root: {path}")

    if path == base:
        raise ValueError(
            "file_name cannot resolve to the artifacts root directory itself."
        )

    if create_parents:
        path.parent.mkdir(parents=True, exist_ok=True)

    return path


def is_safe_artifact_path(
    candidate: Union[str, PathlibPath],
    allowed_roots: Sequence[Union[str, PathlibPath]],
    *,
    require_file: bool = False,
) -> bool:
    """Verify that candidate path resolves strictly within at least one authorized root.

    Used by downstream reporting and publication nodes to verify multi-root image
    containment (_allowed_roots = [_artifact_root, _working_dir, _run_root]) without
    weakening single-root containment for tool artifacts.
    """
    if not candidate:
        return False
    try:
        cand_str = str(candidate).strip()
        if _is_uri_scheme(cand_str):
            return False
        if os.name != "nt" and (
            _WINDOWS_DRIVE_PATTERN.match(cand_str) or cand_str.startswith(r"\\")
        ):
            return False

        cand_obj = PathlibPath(candidate)
        for root in allowed_roots:
            if not root:
                continue
            root_path = PathlibPath(root).resolve()
            cand_path = (
                (root_path / cand_obj).resolve()
                if not cand_obj.is_absolute()
                else cand_obj.resolve()
            )
            if _is_subpath(cand_path, root_path):
                if require_file and (
                    not cand_path.is_file() or cand_path.stat().st_size <= 0
                ):
                    continue
                return True
        return False
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Canonical report figure provenance
# ---------------------------------------------------------------------------


def report_figure_inventory(state, *, working_directory=None, artifact_roots=()):
    """Collect canonical figure metadata without file discovery or input mutation.

    Accept model or serialized envelopes and flat worker results. Duplicate
    identities must agree on their paths; conflicting identities fail closed.
    Roots supply runtime path context, not permission to discover more figures.
    """
    roots = [
        working_directory if working_directory is not None else WORKING_DIRECTORY,
        state.get("artifacts_path"),
        *artifact_roots,
    ]

    def path_keys(value):
        raw = str(value or "").strip().replace("\\", "/")
        if not raw:
            return set()
        norm = os.path.normcase(os.path.normpath(raw))
        path = PathlibPath(raw)
        if path.is_absolute():
            return {norm}
        keys = {norm}
        for root in roots:
            if root:
                keys.add(
                    os.path.normcase(os.path.normpath(str(PathlibPath(root) / path)))
                )
        return keys

    items = []

    def collect(value):
        if value is None:
            return
        if isinstance(value, (list, tuple)):
            for child in value:
                collect(child)
            return
        if isinstance(value, dict) and "visualizations" in value:
            collect(value["visualizations"])
            return
        if hasattr(value, "visualizations"):
            collect(value.visualizations)
            return
        try:
            item = (
                value
                if isinstance(value, DataVisualization)
                else DataVisualization.model_validate(value)
            )
        except Exception as exc:
            raise ValueError(
                "Report figure inventory contains invalid metadata"
            ) from exc
        figure_id = str(item.visualization_id or "").strip()
        keys = path_keys(item.path)
        if not figure_id or not keys:
            raise ValueError("Report figure inventory is missing an ID or path")
        for previous in items:
            same_id = previous.visualization_id == figure_id
            same_path = bool(path_keys(previous.path) & keys)
            if same_id and same_path:
                return
            if same_id or same_path:
                raise ValueError("Report figure inventory has ambiguous IDs or paths")
        items.append(item)

    collect(state.get("visualization_results"))
    collect(state.get("viz_results"))
    return items


def ground_report_figures(inventory, result):
    """Return a deep copy whose figure references match one inventory entry.

    Reconcile missing IDs or paths only when the other field uniquely identifies
    an actual figure. Reject missing, invented or contradictory references.
    File ownership, existence and report completeness remain publication checks.
    """
    result = result.model_copy(deep=True)
    # Only exact metadata paths are copied to output. A missing ID or path can
    # be resolved by the other field, but conflicts are never silently repaired.
    for owner in [result, *(getattr(result, "sections", None) or [])]:
        grounded = []
        for figure in getattr(owner, "expected_figures", None) or []:
            figure_id = str(figure.visualization_id or "").strip()
            path = str(figure.path or "").strip().replace("\\", "/")
            if not figure_id and not path:
                raise ValueError("Report figure reference is missing both ID and path")
            matches = [
                item
                for item in inventory
                if (
                    not figure_id
                    or str(item.visualization_id or "").strip() == figure_id
                )
                and (not path or str(item.path).strip().replace("\\", "/") == path)
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"Report figure reference is not uniquely grounded in the inventory: id={figure_id!r}, path={path!r}"
                )
            grounded.append(matches[0].model_copy(deep=True))
        owner.expected_figures = grounded
    return result
