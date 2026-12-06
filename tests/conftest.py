def pytest_configure(config):
    # Here, not in pyproject.toml: the wheel CI job runs tests/ without it.
    config.addinivalue_line(
        "markers", "build: needs the source tree and the Mojo toolchain"
    )
