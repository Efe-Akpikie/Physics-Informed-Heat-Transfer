import pytest
from src.utils import configure_runtime


@pytest.fixture(autouse=True)
def reproducible_initialization():
    configure_runtime(42)
