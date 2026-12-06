"""Kernels behind a C ABI, built as plain objects without the Mojo runtime.

``scripts/c_abi.py`` builds a shim per unit. This module links them into one
shared library with the runtime stub, then checks the symbol set, agreement
with ``mdsp._core``, and that output does not depend on block size. A C or C++
host such as gen-dsp depends on all three. Design notes: gen-dsp
``docs/dev/mdsp-kernels.md``.
"""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import mdsp

# Needs the source tree and the Mojo compiler. `scripts/` imports stay inside
# the tests so the module collects, and deselects, without them.
pytestmark = pytest.mark.build

SR = 48000.0
FRAMES = 4096
#: `Player` source length: shorter than a test run, so looped playback wraps.
SOURCE_FRAMES = 3000

# (constructor kwargs, modulated param or None, param change between blocks).
# Values are off the defaults so every unit produces signal.
CASES: dict[str, tuple[dict, str | None, tuple[str, float]]] = {
    "Phasor": ({"freq": 220.0}, "freq", ("freq", 330.0)),
    "Sine": ({"freq": 220.0}, "freq", ("freq", 330.0)),
    "Saw": ({"freq": 220.0}, None, ("freq", 1000.0)),
    "Square": ({"freq": 220.0}, None, ("freq", 1000.0)),
    "OnePole": ({"cutoff": 500.0}, "cutoff", ("cutoff", 2000.0)),
    "Biquad": (
        {"mode": "bandpass", "cutoff": 800.0, "q": 4.0},
        None,
        ("cutoff", 3000.0),
    ),
    "Svf": (
        {"mode": "peaking", "cutoff": 800.0, "q": 4.0, "gain": 6.0},
        "cutoff",
        ("q", 1.0),
    ),
    "Gain": ({"gain": 0.5}, "gain", ("gain", 2.0)),
    "Scale": (
        {"lo": 100.0, "hi": 4000.0, "curve": "exponential"},
        None,
        ("hi", 8000.0),
    ),
    "Mix": ({"gain": 0.5, "gain2": 0.3}, None, ("gain", 1.0)),
    "Adsr": (
        {"attack": 0.005, "decay": 0.02, "sustain": 0.5, "gate": 1.0},
        None,
        ("gate", 0.0),
    ),
    "Noise": ({"seed": 7, "color": "pink"}, None, ("seed", 9)),
    "Compressor": (
        {"threshold": -30.0, "ratio": 8.0, "knee": 6.0, "rms": 1.0, "lookahead": 0.003},
        None,
        ("threshold", -10.0),
    ),
    "Shaper": ({"drive": 4.0, "shape": "soft"}, None, ("drive", 1.5)),
    "Reverb": ({"room_size": 0.8, "damping": 0.3, "mix": 0.5}, None, ("mix", 1.0)),
    "Delay": ({"delay": 0.01, "feedback": 0.5, "mix": 0.7}, "delay", ("feedback", 0.8)),
    "Shift": ({"semitones": 5.0, "window": 0.03}, None, ("semitones", -7.0)),
    "Pan": ({"pan": 0.4}, None, ("pan", -0.8)),
    "Width": ({"width": 1.6}, None, ("width", 0.2)),
    "Chorus": (
        {"rate": 1.3, "voices": 3, "spread": 0.5, "feedback": 0.3},
        None,
        ("depth", 0.004),
    ),
    # Played backwards after the change, so the read position crosses the start.
    "Player": ({"rate": 0.7, "loop": True, "position": 0.01}, "rate", ("rate", -1.3)),
}


class Port(ctypes.Structure):
    _fields_ = [("address", ctypes.c_int64), ("channels", ctypes.c_int64)]


def _undefined(obj: Path) -> set[str]:
    out = subprocess.run(
        ["nm", "-u", str(obj)], capture_output=True, text=True, check=True
    ).stdout
    names = {line.split()[-1] for line in out.splitlines() if line.strip()}
    # Mach-O prefixes C symbols with an underscore.
    return {n[1:] for n in names} if sys.platform == "darwin" else names


@pytest.fixture(scope="module")
def objects(tmp_path_factory) -> dict[str, Path]:
    from c_abi import UNITS, build_objects

    return build_objects(list(UNITS), tmp_path_factory.mktemp("c_abi"))


@pytest.fixture(scope="module")
def lib(objects) -> ctypes.CDLL:
    cxx = shutil.which("c++")
    if cxx is None:
        pytest.skip("no C++ compiler")
    from c_abi import write_stubs

    out = next(iter(objects.values())).parent
    stubs = write_stubs(out)
    so = out / ("kernels.dylib" if sys.platform == "darwin" else "kernels.so")
    # Undefined symbols are an error: nothing may come from the Mojo runtime.
    no_undef = [] if sys.platform == "darwin" else ["-Wl,--no-undefined"]
    result = subprocess.run(
        [cxx, "-shared", "-fPIC", "-O2", *no_undef, str(stubs)]
        + [str(o) for o in objects.values()]
        + ["-lm", "-o", str(so)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return ctypes.CDLL(str(so))


class Shim:
    """One kernel instance behind the C ABI, in memory owned by Python."""

    def __init__(self, lib: ctypes.CDLL, name: str, channels: int) -> None:
        from c_abi import UNITS

        self.wide = UNITS[name]
        self.channels = channels
        self._fn = lambda op, res, *args: self._bind(
            lib, f"{name.lower()}_{op}", res, args
        )
        size = self._fn("size", ctypes.c_int64)()
        self._mem = (ctypes.c_uint8 * (size + 64))()
        self.addr = (ctypes.addressof(self._mem) + 63) // 64 * 64
        i64, f64 = ctypes.c_int64, ctypes.c_double
        if self.wide:
            self._fn("init", None, i64, f64, i64)(self.addr, SR, channels)
        else:
            self._fn("init", None, i64, f64)(self.addr, SR)
        self._set = self._fn("set", None, i64, i64, f64)
        self._process = self._fn("process", None, *[i64] * (5 if self.wide else 4))
        self._reset = self._fn("reset", None, i64)
        self._deinit = self._fn("deinit", None, i64)
        self._load = self._fn("load", None, i64, i64, i64) if name == "Player" else None

    @staticmethod
    def _bind(lib, symbol, res, args):
        f = getattr(lib, symbol)
        f.restype, f.argtypes = res, list(args)
        return f

    def set(self, index: int, value: float) -> None:
        self._set(self.addr, index, value)

    def reset(self) -> None:
        self._reset(self.addr)

    def load(self, source: np.ndarray) -> None:
        assert self._load is not None
        self._load(self.addr, source.ctypes.data, source.shape[1])

    def process(self, x: np.ndarray, dst: np.ndarray, mods: list[int]) -> None:
        ports = [Port(x.ctypes.data, self.channels)]
        ports += [Port(a, self.channels) for a in mods]
        ports += [Port(0, 1)] * (4 - len(ports))
        table = (Port * 4)(*ports)
        frames = dst.shape[1]
        args = [self.addr, ctypes.addressof(table), dst.ctypes.data, frames]
        self._process(*args, self.channels) if self.wide else self._process(*args)

    def close(self) -> None:
        self._deinit(self.addr)


def _setup(name: str):
    """A Python unit, its input, modulation signal and `Player` source."""
    from c_abi import UNITS

    kwargs, mod, change = CASES[name]
    channels = 2 if UNITS[name] else 1
    rng = np.random.default_rng(sum(map(ord, name)))
    source = None
    if name == "Player":
        source = (0.5 * rng.standard_normal((channels, SOURCE_FRAMES))).astype(
            np.float32
        )
        unit = mdsp.Player(mdsp.AudioBuffer(source, SR), **kwargs)
    else:
        unit = getattr(mdsp, name)(**kwargs, sample_rate=SR, channels=channels)
    x = (0.5 * rng.standard_normal((channels, FRAMES))).astype(np.float32)
    m = None
    if mod is not None:
        sweep = 1.0 + 0.5 * np.sin(np.arange(FRAMES) * 2e-3)
        m = np.tile((unit._params[mod] * sweep).astype(np.float32), (channels, 1))
    return unit, x, m, mod, change, source


def _open_shim(lib, name: str, unit, source) -> tuple[Shim, list[str]]:
    """A shim set up in the order the Python constructor uses."""
    names = list(unit._impl.param_names())
    shim = Shim(lib, name, unit.channels)
    if source is not None:
        # As `Player.__init__`: load, then set. `reset` would zero `position`.
        shim.reset()
        shim.load(source)
    for p, v in unit._params.items():
        shim.set(names.index(p), float(v))
    if source is None:
        shim.reset()  # as `_Unit.__init__`: starting values without a ramp
    return shim, names


def _mod_addresses(unit, mod: str | None, m: np.ndarray | None) -> list[int]:
    return [
        m.ctypes.data if (m is not None and n == mod) else 0
        for n in unit._impl.input_names()[1:]
    ]


def test_every_registered_unit_has_a_case():
    from c_abi import UNITS

    assert set(UNITS) == set(CASES)


def test_only_stubbed_runtime_symbols(objects):
    if shutil.which("nm") is None:
        pytest.skip("no nm")
    from c_abi import STUBBED

    needed = {
        s
        for obj in objects.values()
        for s in _undefined(obj)
        if s.startswith(("KGEN_", "M_", "Mojo", "AsyncRT"))
    }
    assert needed <= STUBBED, f"new Mojo runtime symbols: {sorted(needed - STUBBED)}"


@pytest.mark.parametrize("name", sorted(CASES))
def test_matches_core(lib, name):
    """Same kernel, same flags: the shim and `_core` agree bit for bit."""
    unit, x, m, mod, (param, value), source = _setup(name)
    shim, names = _open_shim(lib, name, unit, source)
    mods = _mod_addresses(unit, mod, m)
    try:
        for block in range(3):
            if block == 1:
                setattr(unit, param, value)
                shim.set(names.index(param), float(unit._params[param]))
            expected = np.zeros_like(x)
            got = np.zeros_like(x)
            unit._impl.process(x.ctypes.data, expected.ctypes.data, FRAMES, mods)
            shim.process(x, got, mods)
            np.testing.assert_array_equal(got, expected, err_msg=f"block {block}")
        assert np.sqrt(np.mean(expected**2)) > 0, "case produces silence"
    finally:
        shim.close()


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("block", [64, 1])
def test_block_size_independent(lib, name, block):
    """Chunked calls match one large call, with a `set` on a chunk boundary."""
    unit, x, m, mod, (param, value), source = _setup(name)

    def render(size: int) -> np.ndarray:
        shim, names = _open_shim(lib, name, unit, source)
        y = np.zeros_like(x)
        try:
            for start in range(0, FRAMES, size):
                if start == FRAMES // 2:
                    shim.set(names.index(param), float(value))
                # Wide kernels read planar ports, so each chunk must be contiguous.
                xs = np.ascontiguousarray(x[:, start : start + size])
                ms = (
                    None
                    if m is None
                    else np.ascontiguousarray(m[:, start : start + size])
                )
                ys = np.zeros_like(xs)
                shim.process(xs, ys, _mod_addresses(unit, mod, ms))
                y[:, start : start + size] = ys
        finally:
            shim.close()
        return y

    np.testing.assert_array_equal(render(block), render(FRAMES // 2))


# A failed bounds check in checked `List` indexing is the path that reaches
# `KGEN_CompilerRT_fprintf` (in `Reverb`). It formats the message, then traps.
BOUNDS_PROBE = """\
@export
def probe_read(i: Int) abi("C") -> Float32:
    var values = List[Float32](length=4, fill=1.5)
    return values[i]
"""

BOUNDS_MAIN = r"""
#include <cstdio>
#include <cstdlib>
extern "C" float probe_read(long long);
int main(int argc, char **argv) {
  std::printf("%g\n", probe_read(std::atoll(argv[1])));
  return 0;
}
"""


@pytest.fixture(scope="module")
def bounds_probe(tmp_path_factory) -> Path:
    cxx = shutil.which("c++")
    if cxx is None:
        pytest.skip("no C++ compiler")
    from c_abi import build_object, write_stubs

    out = tmp_path_factory.mktemp("bounds")
    src = out / "probe.mojo"
    src.write_text(BOUNDS_PROBE)
    obj = build_object(src)
    if shutil.which("nm") is not None:
        assert "KGEN_CompilerRT_fprintf" in _undefined(obj), "probe no longer uses it"
    main = out / "main.cpp"
    main.write_text(BOUNDS_MAIN)
    exe = out / "probe"
    subprocess.run(
        [cxx, "-O2", str(main), str(write_stubs(out)), str(obj), "-lm", "-o", str(exe)],
        check=True,
    )
    return exe


def test_in_bounds_read_passes_the_check(bounds_probe):
    result = subprocess.run(
        [str(bounds_probe), "3"], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "1.5"


def test_failed_bounds_check_reports_through_the_stub(bounds_probe):
    """The stubbed `fprintf` formats the assertion message, then the kernel traps.

    Mojo writes the message to stdout, not stderr.
    """
    result = subprocess.run(
        [str(bounds_probe), "7"], capture_output=True, text=True, check=False
    )
    assert result.returncode != 0
    assert "probe.mojo:4:" in result.stdout
    assert (
        "Assert Error: index 7 is out of bounds, valid range is 0 to 3" in result.stdout
    )
