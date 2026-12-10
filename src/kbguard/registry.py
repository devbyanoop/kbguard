from importlib.metadata import EntryPoint, entry_points
from typing import Literal

from kbguard.adapters.base import VectorStoreAdapter
from kbguard.checks.base import Check

# kbguard's own built-in adapters/checks register via entry points the
# same way a third-party package would, via its own pyproject.toml. This
# also keeps heavy optional deps honest: a check's module (and its
# faiss/datasketch-style imports) is only imported when load_check()
# actually runs, so disabled checks never pay the import cost.
_GROUPS: dict[str, str] = {
    "adapters": "kbguard.adapters",
    "checks": "kbguard.checks",
}


class RegistryError(Exception):
    """Raised when a requested adapter/check name isn't registered."""


def list_available(group: Literal["adapters", "checks"]) -> list[str]:
    eps = entry_points(group=_GROUPS[group])
    return sorted(ep.name for ep in eps)


def _find_entry_point(group: Literal["adapters", "checks"], name: str) -> EntryPoint:
    eps = entry_points(group=_GROUPS[group])
    for ep in eps:
        if ep.name == name:
            return ep
    available = ", ".join(sorted(ep.name for ep in eps)) or "(none registered)"
    singular = group[:-1]
    raise RegistryError(f"No {singular} named {name!r} is registered. Available: {available}")


def load_adapter(name: str) -> type[VectorStoreAdapter]:
    ep = _find_entry_point("adapters", name)
    return ep.load()  # type: ignore[no-any-return]


def load_check(name: str) -> type[Check]:
    ep = _find_entry_point("checks", name)
    return ep.load()  # type: ignore[no-any-return]
