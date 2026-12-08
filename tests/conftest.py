"""The real config.toml turns the AI fact check on. Tests never call a real AI: unless a test
asks for it (marker `real_factcheck`), the fact check is a no-op."""
import pytest


@pytest.fixture(autouse=True)
def _no_live_fact_check(request, monkeypatch):
    if request.node.get_closest_marker("real_factcheck"):
        return
    from briefing import factcheck
    monkeypatch.setattr(factcheck, "fact_check", lambda cfg, text, articles, models, log=print: (text, None))


def pytest_configure(config):
    config.addinivalue_line("markers", "real_factcheck: run the real fact_check function (with a fake AI)")


@pytest.fixture(autouse=True)
def _no_live_benchmark(monkeypatch):
    """The benchmark reads Google News: tests never go online (they give their own headlines)."""
    from briefing import benchmark
    monkeypatch.setattr(benchmark, "fetch_headlines", lambda settings, log=print: [])
