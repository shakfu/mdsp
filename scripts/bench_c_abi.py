"""Time per-frame ``tick`` against 64-frame ``process`` through the C ABI shims.

A C++ host calls ``tick`` once per frame where a graph feeds a kernel's output
back to its input, and ``process`` per block elsewhere. Usage::

    uv run python scripts/bench_c_abi.py [--cpu N] [Unit ...]

Units default to Gain, Svf and Reverb. Only mono units export ``tick``.

Absolute times move with the CPU clock, so on Linux the benchmark is pinned to
one core and that core's clock is sampled while it runs. Compare runs by the
tick/process ratio, or by times taken at the same clock. For stable clocks, set
the ``performance`` governor and disable boost first.
"""

from __future__ import annotations

import argparse
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from c_abi import UNITS, build_objects, write_stubs

HERE = Path(__file__).resolve().parent
CPUFREQ = Path("/sys/devices/system/cpu")
SAMPLE_SECONDS = 0.005


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _clock_state(cpu: int) -> str:
    """Governor, energy preference and boost, as far as sysfs exposes them."""
    base = CPUFREQ / f"cpu{cpu}" / "cpufreq"
    fields = {
        "governor": _read(base / "scaling_governor"),
        "epp": _read(base / "energy_performance_preference"),
        "boost": _read(CPUFREQ / "cpufreq" / "boost"),
        "no_turbo": _read(CPUFREQ / "intel_pstate" / "no_turbo"),
    }
    return ", ".join(f"{k}={v}" for k, v in fields.items() if v is not None)


def _sample_clock(cpu: int, stop: threading.Event, out: list[int]) -> None:
    path = CPUFREQ / f"cpu{cpu}" / "cpufreq" / "scaling_cur_freq"
    while True:
        khz = _read(path)
        if khz is not None and khz.isdigit():
            out.append(int(khz) // 1000)
        if stop.wait(SAMPLE_SECONDS):
            return


def _run_pinned(exe: Path, cpu: int | None) -> list[int]:
    """Run *exe* on *cpu*; return its clock samples in MHz (empty if unavailable)."""
    if cpu is None:
        subprocess.run([str(exe)], check=True)
        return []
    # The child inherits the affinity set here, before its first instruction.
    own = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {cpu})
    try:
        proc = subprocess.Popen([str(exe)])
    finally:
        os.sched_setaffinity(0, own)
    samples: list[int] = []
    stop = threading.Event()
    sampler = threading.Thread(target=_sample_clock, args=(cpu, stop, samples))
    sampler.start()
    try:
        code = proc.wait()
    finally:
        stop.set()
        sampler.join()
    if code != 0:
        raise subprocess.CalledProcessError(code, str(exe))
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("units", nargs="*", default=["Gain", "Svf", "Reverb"])
    parser.add_argument(
        "--cpu", type=int, help="core to pin to (Linux); default: highest allowed"
    )
    args = parser.parse_args()

    mono = [n for n, wide in UNITS.items() if not wide]
    bad = [n for n in args.units if n not in mono]
    if bad:
        sys.exit(f"not a mono unit: {', '.join(bad)}; choose from {', '.join(mono)}")
    cxx = shutil.which("c++")
    if cxx is None:
        sys.exit("no C++ compiler")

    cpu: int | None = None
    if hasattr(os, "sched_setaffinity"):
        allowed = os.sched_getaffinity(0)
        cpu = max(allowed) if args.cpu is None else args.cpu
        if cpu not in allowed:
            sys.exit(f"cpu {cpu} not in this process's affinity set {sorted(allowed)}")
        print(f"cpu {cpu}: {_clock_state(cpu) or 'no cpufreq info'}", flush=True)
    else:
        print("no sched_setaffinity on this platform: running unpinned", flush=True)

    with tempfile.TemporaryDirectory(prefix="mdsp-bench-") as tmp:
        out = Path(tmp)
        objects = build_objects(args.units, out)
        units = " ".join(f"X({n.lower()})" for n in args.units)
        exe = out / "bench"
        subprocess.run(
            [cxx, "-O2", f"-DUNITS={units}", str(HERE / "bench_c_abi.cpp")]
            + [str(write_stubs(out)), *map(str, objects.values()), "-lm"]
            + ["-o", str(exe)],
            check=True,
        )
        mhz = _run_pinned(exe, cpu)

    if mhz:
        print(
            f"clock MHz over {len(mhz)} samples: min {min(mhz)}, "
            f"median {statistics.median(mhz):.0f}, max {max(mhz)}"
        )


if __name__ == "__main__":
    main()
