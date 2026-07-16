from __future__ import annotations

import logging
from unittest.mock import patch

from src import flow_backend


def test_auto_flow_backend_passes_dis_preset_to_dis_constructor() -> None:
    class FakeVPI:
        def __init__(self) -> None:
            raise RuntimeError("no vpi")

    class FakeDIS:
        name = "dis"

        def __init__(self, preset: str = "medium") -> None:
            self.preset = preset

    with patch.object(flow_backend, "VPIBackend", FakeVPI), patch.object(flow_backend, "DISBackend", FakeDIS):
        backend = flow_backend.create_flow_backend("auto", dis_preset="medium", logger=logging.getLogger("test"))

    assert backend.name == "dis"
    assert backend.preset == "medium"
