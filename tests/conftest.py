import pytest

from clinical_lakehouse.config import LakehouseConfig
from clinical_lakehouse.lakehouse import LocalDeltaLayer
from clinical_lakehouse.pipeline import Pipeline


@pytest.fixture(scope="session")
def built(tmp_path_factory):
    """One local-engine pipeline build shared across tests."""
    root = tmp_path_factory.mktemp("lakehouse")
    config = LakehouseConfig(root=root, engine="local", n_encounters=120)
    layer = LocalDeltaLayer()
    result = Pipeline(config, layer).run()
    return config, layer, result
