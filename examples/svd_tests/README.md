
### SVD threading

POD uses JAX's CPU SVD in double precision when JAX is installed, and SciPy's
otherwise (`ROM_AM_SVD_BACKEND=auto`, `jax` or `scipy`). With either backend, the
BLAS thread limit defaults to the number of full-speed physical cores, capped by
the number of logical CPUs available to the process through CPU affinity:

- Apple Silicon: performance cores only (`hw.perflevel0.physicalcpu`, 4 on an M1).
- Hybrid Intel CPUs on Linux (12th gen and later): physical P-cores, when
  `/sys/devices/cpu_core/cpus` is exposed (often not under WSL).
- Otherwise: physical cores, so hyperthread siblings are not counted.

Hyperthread siblings and efficiency cores slow a multithreaded SVD down: each step
is split evenly between threads and waits for the slowest one (see `out-arm64.log`,
where 4 threads is fastest on an M1 and 8 is several times slower). If core
detection is unavailable, it warns and uses one thread.

Override the limit with a positive integer, for example:

```bash
ROM_AM_SVD_THREADS=6 python your_script.py
```

The best count depends on the matrix shape and hardware. This setting controls
BLAS parallelism, not the total number of JAX/XLA worker threads. Previous BLAS
limits are restored after the SVD completes. Because BLAS limits are process-wide,
POD SVD calls are serialized; unrelated BLAS work in other Python threads
can also be affected while an SVD is running, including on free-threaded Python.
The snapshot algorithm is unchanged.

The limit only applies to BLAS libraries that threadpoolctl can control (OpenBLAS,
MKL, BLIS). Apple Accelerate, used by the NumPy and SciPy pip wheels on macOS,
cannot be limited, so there the setting has no effect.
