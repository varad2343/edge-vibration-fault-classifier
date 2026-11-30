import pytest

from vibfault.cbuild import build_host
from vibfault.export import write_header
from vibfault.pipeline import evaluate, run


@pytest.fixture(scope="session")
def trained():
    """Train once per session; deterministic seeds."""
    return run()


@pytest.fixture(scope="session")
def metrics(trained):
    return evaluate(trained)


@pytest.fixture(scope="session")
def header_dir(trained, tmp_path_factory):
    d = tmp_path_factory.mktemp("header")
    write_header(trained.qm, d / "model_data.h")
    return d


@pytest.fixture(scope="session")
def host_exe(header_dir, tmp_path_factory):
    return build_host(header_dir, tmp_path_factory.mktemp("hostbuild"))
