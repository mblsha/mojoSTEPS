# SPDX-License-Identifier: BSD-3-Clause
"""Interleave matched CPU libraries and measure worker scaling on Apple silicon."""
import argparse
import ctypes
import gc
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import time
from mojosteps import Forecast, ForecastConfig
from mojosteps.synthetic import rain_cells
from validate_regional import comparison, digest


def run(args):
    libraries = {"baseline": args.baseline.resolve(), "candidate": args.candidate.resolve()}
    report = dict(
        platform=platform.platform(),
        host=platform.node(),
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        if (Path(__file__).resolve().parents[1] / ".git").exists()
        else None,
        libraries={
            key: dict(
                name=p.name,
                sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                manifest=json.loads(p.with_suffix(".manifest.json").read_text())
                if p.with_suffix(".manifest.json").exists()
                else None,
            )
            for key, p in libraries.items()
        },
        cases=[],
        worker_scaling=[],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for size in args.sizes:
        config = ForecastConfig(size=size)
        h, v = rain_cells(size=size)
        engines = {key: Forecast("cpu", library=path, config=config) for key, path in libraries.items()}
        addresses = [ctypes.cast(e._entry, ctypes.c_void_p).value for e in engines.values()]
        if addresses[0] == addresses[1]:
            raise RuntimeError("Both CPU paths loaded the same native entrypoint.")
        cold = {}
        warm = {}
        for key, e in engines.items():
            gc.collect()
            t0 = time.perf_counter()
            warm[key] = e.forecast(h, v, args.leads, members=args.members, workers=args.workers)
            cold[key] = time.perf_counter() - t0
        result = comparison(warm["baseline"], warm["candidate"], config.precip_thr)
        assert result["accepted"], result
        hashes = {key: digest(value) for key, value in warm.items()}
        del warm
        row = dict(
            size=size,
            members=args.members,
            leads=args.leads,
            workers=args.workers,
            cold_seconds=cold,
            seconds={key: [] for key in engines},
            comparison=result,
            output_sha256=hashes,
        )
        for repeat in range(args.repeats):
            order = ["baseline", "candidate"] if repeat % 2 == 0 else ["candidate", "baseline"]
            for key in order:
                gc.collect()
                start = time.perf_counter()
                actual = engines[key].forecast(h, v, args.leads, members=args.members, workers=args.workers)
                row["seconds"][key].append(time.perf_counter() - start)
                assert digest(actual) == hashes[key], "forecast changed between repeats"
                del actual
            print("CPU", size, repeat, {key: round(row["seconds"][key][-1], 4) for key in engines}, flush=True)
        row["median_seconds"] = {key: statistics.median(values) for key, values in row["seconds"].items()}
        row["speedup"] = row["median_seconds"]["baseline"] / row["median_seconds"]["candidate"]
        report["cases"].append(row)

        # Worker scaling for candidate
        wlist = [1, 4, 8, 12, 16, 20] if size == 192 else [8, 12, 16, 20]
        for w in wlist:
            samples = []
            for _ in range(3):
                gc.collect()
                t0 = time.perf_counter()
                actual = engines["candidate"].forecast(h, v, args.leads, members=args.members, workers=w)
                samples.append(time.perf_counter() - t0)
                assert digest(actual) == hashes["candidate"]
                del actual
            med = statistics.median(samples)
            report["worker_scaling"].append(dict(size=size, workers=w, samples=samples, median_seconds=med))
            print(f"CPU_SCALE {size} w={w}: median={med:.4f}s samples={[round(x, 4) for x in samples]}", flush=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--sizes", nargs="+", type=int, choices=[64, 128, 192, 256, 512], default=[192, 512])
    p.add_argument("--members", type=int, default=96)
    p.add_argument("--leads", type=int, default=14)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--repeats", type=int, default=6)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
