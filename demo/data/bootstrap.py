"""
demo.data.bootstrap
===================

Fault-tolerant start-up of experiment persistence (C-31).

The application can run without persistence: when the database, repository
or experiment manager cannot be created, the failure is reported and the
caller continues with ``None`` components instead of crashing at start-up.

All constructors are injected so this module can be tested with temporary
or failing factories and never touches the project database by itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional


@dataclass
class PersistenceContext:
    database: Optional[Any] = None
    repository: Optional[Any] = None
    experiment_manager: Optional[Any] = None
    error_type: Optional[str] = None
    failed_stage: Optional[str] = None

    @property
    def repository_available(self) -> bool:
        return self.repository is not None

    @property
    def trials_available(self) -> bool:
        return self.experiment_manager is not None

    def describe_error(self) -> Optional[str]:
        if self.error_type is None:
            return None
        return f"{self.failed_stage}: {self.error_type}"


def open_persistence(
    *,
    session_id: str,
    mode: str,
    notes: str,
    database_factory: Callable[[], Any],
    repository_factory: Callable[[Any], Any],
    migrate: Callable[[Any], Any],
    manager_factory: Callable[[Any, str], Any],
    log: Callable[[str], None] = print,
) -> PersistenceContext:
    """Create database, repository and experiment manager, tolerating failure."""
    context = PersistenceContext()

    try:
        context.database = database_factory()
    except Exception as exc:
        context.error_type, context.failed_stage = type(exc).__name__, "database"
        log(f"[App] Experiment database unavailable ({type(exc).__name__}); running without persistence.")
        return context

    try:
        repository = repository_factory(context.database)
        migrate(repository)
        context.repository = repository
    except Exception as exc:
        context.error_type, context.failed_stage = type(exc).__name__, "repository"
        log(f"[App] Experiment repository unavailable ({type(exc).__name__}); running without persistence.")
        return context

    try:
        context.repository.start_session(session_id=session_id, mode=mode, notes=notes)
    except Exception as exc:
        # Non-fatal, as before: the session row is informational.
        log(f"[App] Failed to record session start in DB: {type(exc).__name__}")

    try:
        context.experiment_manager = manager_factory(context.repository, session_id)
    except Exception as exc:
        context.error_type, context.failed_stage = type(exc).__name__, "experiment_manager"
        log(f"[App] Experiment manager unavailable ({type(exc).__name__}); validation trials will not be saved to the database.")
    return context
