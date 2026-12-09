import os
import sys

import numpy as np
import PIL.Image
import pytest
import torch

from sculptors.testing import sphere_mesh, tiny_sparseflow_pipeline

# the conversion scripts are not part of the package: the tests import them from the repository
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))


@pytest.fixture(scope="session")
def sphere():
    return sphere_mesh(40)


@pytest.fixture(scope="session")
def image():
    rng = np.random.RandomState(0)
    return PIL.Image.fromarray((rng.rand(64, 64, 3) * 255).astype(np.uint8))


@pytest.fixture(scope="session")
def tiny_pipe():
    return tiny_sparseflow_pipeline()


@pytest.fixture(scope="session")
def tiny_repo(tiny_pipe, tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny_repo")
    tiny_pipe.save_pretrained(str(path))
    return str(path)


@pytest.fixture
def gen():
    return torch.Generator("cpu").manual_seed(0)


@pytest.fixture(autouse=True)
def _seed():
    """Every test starts from the same random state, whatever ran before it."""
    torch.manual_seed(0)
    np.random.seed(0)
