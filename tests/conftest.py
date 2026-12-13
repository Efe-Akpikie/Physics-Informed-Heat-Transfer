import pytest
from src.config import Config
from src.utils import configure_cpu


@pytest.fixture(autouse=True)
def cpu_seed():
    configure_cpu(Config(threads=1))
