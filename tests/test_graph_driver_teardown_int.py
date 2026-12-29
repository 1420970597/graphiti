"""
Copyright 2024, Zep Software, Inc.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import pytest

from tests.helpers_test import GraphProvider, group_id

pytest_plugins = ('pytest_asyncio',)


@pytest.mark.asyncio
async def test_graph_driver_fixture_teardown_after_closed_driver(graph_driver):
    """Regression: tests may close the yielded driver; teardown must still complete.

    Mirrors test_episodic_edge and friends, which close ``graph_driver`` at the
    end of the test body.  Before the fix, the fixture's finally block called
    ``clear_data`` on the (now closed) yielded driver and raised
    ``DriverError: Driver closed`` during teardown.
    """
    if graph_driver.provider == GraphProvider.FALKORDB:
        graph_driver = graph_driver.clone(database=group_id)

    await graph_driver.execute_query('RETURN 1')
    await graph_driver.close()

    # Teardown runs after this point.  If it raises, pytest records a teardown
    # error for this test, failing the run.  Reaching the end of the test body
    # is only half the assertion; the absence of teardown errors is the other.
