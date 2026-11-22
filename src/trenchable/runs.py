"""The runs a notebook session has opened: a short name for each, and its configuration.

Every view in `nb` and `lanes` takes that name as its first argument and finds the run's files
through `cfg(name)`."""
_RUNS = {}


def register(key, config):
    _RUNS[key] = config
    return key


def cfg(key):
    if key not in _RUNS:
        raise KeyError(f"no run called {key!r} is open; open one with trenchable.nb.Run('config.yaml')")
    return _RUNS[key]
