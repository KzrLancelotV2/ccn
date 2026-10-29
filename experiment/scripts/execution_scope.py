"""Operational exclusions; never modify the frozen scientific configuration."""
import json
from functools import lru_cache
from pathlib import Path

R = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=8)
def _excluded_for_revision(mtime_ns):
    return frozenset(json.loads((R/'manifests/execution_scope.json').read_text()).get('excluded_methods', []))


def excluded_methods():
    path = R/'manifests/execution_scope.json'
    return _excluded_for_revision(path.stat().st_mtime_ns) if path.exists() else frozenset()


def method_enabled(method):
    return method not in excluded_methods()
