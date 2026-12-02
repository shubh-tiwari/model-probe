import pytest

from model_probe.core.dataset import load_dataset
from model_probe.synthetic.generate import write_demo


@pytest.fixture(scope="session")
def demo(tmp_path_factory):
    return load_dataset(write_demo(tmp_path_factory.mktemp("demo")))
