"""Build mdsp kernels as C ABI objects that link without the Mojo runtime.

Each unit gets an ``abi("C")`` shim, compiled with ``mojo build --emit object``
and the flags ``_core.so`` uses. A C++ stub (`STUBS`) supplies the few
``KGEN_CompilerRT_*`` symbols the objects need. Used by ``tests/test_c_abi.py``
and ``scripts/bench_c_abi.py``.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hatch_build import MOJO_ROOT, target_flags

#: Runtime symbols the objects need, all provided by `STUBS`. A new one means a
#: kernel started using more of the Mojo runtime; stub it or avoid it.
STUBBED = {
    "KGEN_CompilerRT_AlignedAlloc",
    "KGEN_CompilerRT_AlignedFree",
    "KGEN_CompilerRT_fprintf",
}

# The names are private to the Mojo runtime. Signatures were read from call sites
# in the objects; tests/test_c_abi.py runs all three.
STUBS = r"""
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
extern "C" {
void *KGEN_CompilerRT_AlignedAlloc(size_t align, size_t size) {
  void *p = nullptr;
  if (align < sizeof(void *)) align = sizeof(void *);
  return posix_memalign(&p, align, size) == 0 ? p : nullptr;
}
void KGEN_CompilerRT_AlignedFree(void *p) { free(p); }
int KGEN_CompilerRT_fprintf(void *f, const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  int r = vfprintf(static_cast<FILE *>(f), fmt, ap);
  va_end(ap);
  return r;
}
}
"""

SHIM = """\
from std.sys import size_of
from dsp import {K}, Ports, SamplePtr

comptime P = Pointer[{K}, MutAnyOrigin]

@export
def {k}_size() abi("C") -> Int:
    return size_of[{K}]()

@export
def {k}_init(a: Int, sr: Float64{ch_param}) abi("C"):
    P(unsafe_from_address=a).unsafe_write({K}(sr{ch_arg}))

@export
def {k}_deinit(a: Int) abi("C"):
    _ = P(unsafe_from_address=a).unsafe_take_pointee()

@export
def {k}_set(a: Int, i: Int, v: Float64) abi("C"):
    P(unsafe_from_address=a)[].set(i, v)

@export
def {k}_reset(a: Int) abi("C"):
    P(unsafe_from_address=a)[].reset()

@export
def {k}_process(a: Int, ins: Int, dst: Int, n: Int{ch_param}) abi("C"):
    P(unsafe_from_address=a)[].process(
        Ports(unsafe_from_address=ins), SamplePtr(unsafe_from_address=dst), n{ch_arg}
    )
"""

TICK = """
@export
def {k}_tick(a: Int, x: Float32) abi("C") -> Float32:
    return P(unsafe_from_address=a)[].tick(x)
"""


# Copies the source into a new allocation, so a host calls it off the audio
# thread. A negative frame count loads an empty source.
LOAD = """
@export
def {k}_load(a: Int, src: Int, frames: Int) abi("C"):
    P(unsafe_from_address=a)[].load(src, max(frames, 0))
"""

#: Exports beyond the `Processor`/`WideProcessor` contract, by unit.
EXTRA = {"Player": LOAD}


def _registered_units() -> dict[str, bool]:
    """Unit name -> True for a `WideProcessor`, from the `_core.mojo` registrations."""
    src = (MOJO_ROOT / "_core.mojo").read_text()
    found = re.findall(r"_add_(wide_)?bank\[(\w+)\]\(m,", src)
    return {name: bool(wide) for wide, name in found}


#: `Player` is registered by hand, as `PyPlayer`, because it also takes a source.
UNITS = _registered_units() | {"Player": True}


def find_mojo() -> str:
    mojo = shutil.which("mojo", path=str(Path(sys.executable).parent)) or shutil.which(
        "mojo"
    )
    if mojo is None:
        raise RuntimeError("mojo compiler not found")
    return mojo


def shim_source(name: str) -> str:
    """The ``abi("C")`` shim for unit *name*; mono units also export ``tick``."""
    wide = UNITS[name]
    k = name.lower()
    code = SHIM.format(
        K=name,
        k=k,
        ch_param=", ch: Int" if wide else "",
        ch_arg=", ch" if wide else "",
    )
    if not wide:
        code += TICK.format(k=k)
    if name in EXTRA:
        code += EXTRA[name].format(k=k)
    return code


def build_object(src: Path, mojo: str | None = None) -> Path:
    """Compile the Mojo file *src* into an object beside it, with mdsp's flags."""
    mojo = mojo or find_mojo()
    obj = src.with_suffix(".o")
    result = subprocess.run(
        [mojo, "build", "--emit", "object", *target_flags(), "-I", str(MOJO_ROOT)]
        + [str(src), "-o", str(obj)],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"{src.name}:\n{result.stdout}{result.stderr}")
    return obj


def build_objects(names: list[str], out: Path) -> dict[str, Path]:
    """Compile each unit's shim into ``out/<unit>.o``, in parallel."""
    mojo = find_mojo()
    sources = []
    for name in names:
        src = out / f"{name.lower()}.mojo"
        src.write_text(shim_source(name))
        sources.append(src)
    with ThreadPoolExecutor() as pool:
        objs = list(pool.map(lambda s: build_object(s, mojo), sources))
    return dict(zip(names, objs))


def write_stubs(out: Path) -> Path:
    stubs = out / "stubs.cpp"
    stubs.write_text(STUBS)
    return stubs
