"""Regression tests for issue #23: the Neptune quickstart must not clear data or indices."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from graphiti_core.driver.neptune.operations.graph_ops import NeptuneGraphMaintenanceOperations

REPO_ROOT = Path(__file__).resolve().parents[1]
QUICKSTART_PATH = REPO_ROOT / 'examples' / 'quickstart' / 'quickstart_neptune.py'


class RecordingNeptuneMaintenanceDriver:
    """Fake Neptune driver that records every maintenance call."""

    def __init__(self, calls: list[str]):
        self.calls = calls
        self.graph_ops = self

    async def create_aoss_indices(self):
        self.calls.append('create_aoss_indices')

    async def delete_aoss_indices(self):
        self.calls.append('delete_aoss_indices')

    async def clear_data(self, driver):
        self.calls.append('clear_data')


class QuickstartFakeDriver(RecordingNeptuneMaintenanceDriver):
    def __init__(self, calls: list[str], **driver_kwargs):
        super().__init__(calls)
        self.driver_kwargs = driver_kwargs


class QuickstartFakeGraphiti:
    def __init__(self, calls: list, graph_driver):
        self.calls = calls
        self.driver = graph_driver

    async def build_indices_and_constraints(self, delete_existing: bool = False):
        self.calls.append(('build_indices_and_constraints', delete_existing))

    async def add_episode(self, **kwargs):
        self.calls.append(('add_episode', kwargs['group_id']))

    async def build_communities(self, group_ids):
        self.calls.append(('build_communities', tuple(group_ids)))

    async def search(self, query, **kwargs):
        self.calls.append(('search', kwargs.get('scope', 'edges')))
        return SimpleNamespace(edges=[], nodes=[])

    async def close(self):
        self.calls.append('close')


def _load_quickstart_module():
    spec = importlib.util.spec_from_file_location('quickstart_neptune_under_test', QUICKSTART_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.asyncio
async def test_neptune_quickstart_main_never_clears_data_or_indices(monkeypatch):
    # The example reads these at import time; fake values keep it fully offline.
    monkeypatch.setenv('NEPTUNE_HOST', 'neptune-db://example.invalid:8182')
    monkeypatch.setenv('AOSS_HOST', 'aoss.example.invalid')
    quickstart = _load_quickstart_module()
    calls: list = []

    with (
        patch.object(
            quickstart,
            'NeptuneDriver',
            lambda **kwargs: QuickstartFakeDriver(calls, **kwargs),
        ),
        patch.object(
            quickstart,
            'Graphiti',
            lambda graph_driver: QuickstartFakeGraphiti(calls, graph_driver),
        ),
    ):
        await quickstart.main()

    assert 'delete_aoss_indices' not in calls
    assert 'clear_data' not in calls
    # Normal initialization is the non-destructive default path.
    assert ('build_indices_and_constraints', False) in calls
    # All writes and reads stay inside the dedicated example group.
    assert ('add_episode', 'quickstart') in calls
    assert ('build_communities', ('quickstart',)) in calls
    assert ('search', 'edges') in calls
    assert ('search', 'nodes') in calls
    assert calls[-1] == 'close'


@pytest.mark.asyncio
async def test_neptune_build_indices_and_constraints_default_is_non_destructive():
    calls: list[str] = []
    driver = RecordingNeptuneMaintenanceDriver(calls)
    operations = NeptuneGraphMaintenanceOperations(driver)  # type: ignore[arg-type]

    await operations.build_indices_and_constraints(driver)  # type: ignore[arg-type]

    assert calls == ['create_aoss_indices']


@pytest.mark.asyncio
async def test_neptune_build_indices_and_constraints_deletes_only_when_explicitly_requested():
    calls: list[str] = []
    driver = RecordingNeptuneMaintenanceDriver(calls)
    operations = NeptuneGraphMaintenanceOperations(driver)  # type: ignore[arg-type]

    await operations.build_indices_and_constraints(driver, delete_existing=True)  # type: ignore[arg-type]

    assert calls == ['delete_aoss_indices', 'create_aoss_indices']
