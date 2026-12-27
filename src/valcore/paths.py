"""Filesystem locations for valcore state, all rooted at ``~/.valcore``.

``VALCORE_HOME`` overrides the root so tests and CI never touch a real home
directory. On POSIX, directories are created with mode ``0700``; Windows uses
the current account's filesystem ACLs. An existing directory is left as-is.
"""

import os
import re
import warnings
from pathlib import Path

_SAFE_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)


def _ensure_dir(path: Path) -> Path:
    """Create ``path`` privately where POSIX modes exist; leave an existing dir alone."""
    if not path.exists():
        path.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            path.chmod(0o700)
    return path


def warn_if_permissive(path: Path, expected_mode: int = 0o600) -> None:
    """Emit a UserWarning on POSIX when ``path`` is group- or world-accessible."""
    if os.name == "nt" or not path.exists():
        return
    mode = path.stat().st_mode & 0o777
    if mode & 0o077:
        warnings.warn(
            f"Path {path} has permissive mode {mode:03o}; "
            f"run 'chmod {expected_mode:03o} {path}' to restrict it.",
            UserWarning,
            stacklevel=2,
        )


def restrict_file_permissions(path: Path) -> None:
    """Set mode ``0600`` on ``path`` when running on POSIX and ``path`` exists."""
    if os.name != "nt" and path.exists():
        path.chmod(0o600)


def home_dir() -> Path:
    """Return the valcore home directory, creating it on first call.

    Uses ``$VALCORE_HOME`` when set, otherwise ``~/.valcore``. POSIX directories
    are restricted to mode ``0700``; Windows uses filesystem ACLs.
    """
    env = os.environ.get("VALCORE_HOME")
    root = Path(env) if env else Path.home() / ".valcore"
    return _ensure_dir(root)


def config_path() -> Path:
    """Return the path to ``config.toml`` under the home directory."""
    return home_dir() / "config.toml"


def credentials_path() -> Path:
    """Return the path to ``credentials.toml`` under the home directory."""
    return home_dir() / "credentials.toml"


def default_db_path() -> Path:
    """Return the default SQLite database path under the home directory."""
    return home_dir() / "valcore.db"


def projects_dir() -> Path:
    """Return the projects directory under the home directory, creating it on demand."""
    return _ensure_dir(home_dir() / "projects")


def _validate_slug(slug: str) -> None:
    if (
        not slug
        or "/" in slug
        or "\\" in slug
        or ".." in slug
        or not _SAFE_SLUG_RE.fullmatch(slug)
        or slug in WINDOWS_RESERVED_NAMES
    ):
        raise ValueError(f"Invalid project slug {slug!r}.")


def project_dir(slug: str) -> Path:
    """Return the directory for named project ``slug``, creating it on demand."""
    _validate_slug(slug)
    return _ensure_dir(projects_dir() / slug)


def project_db_path(slug: str, *, create: bool = True) -> Path:
    """Return the SQLite database path for ``slug``."""
    if slug == "default":
        return default_db_path()
    _validate_slug(slug)
    if create:
        return project_dir(slug) / "valcore.db"
    return home_dir() / "projects" / slug / "valcore.db"


def logs_dir() -> Path:
    """Return the logs directory under the home directory, creating it on demand."""
    return _ensure_dir(home_dir() / "logs")
