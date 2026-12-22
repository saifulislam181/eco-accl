"""Non-destructive tensor stress harness (NDTSH), v2: measures, never simulates."""
import time
import statistics
import logging

from config import (DEFAULT_TRIAL_DURATION_SEC, DEFAULT_TRIALS, DEFAULT_MATRIX_SIZE,
                    WARMUP_ITERS, SAMPLE_HZ, ALLOW_TF32)
from src.telemetry.telemetry_extractor import TelemetrySampler

try:
    import torch
    TORCH_IMPORT_ERROR = None
except Exception as e:                       # ImportError or a broken CUDA install
    torch = None
    TORCH_IMPORT_ERROR = f"{type(e).__name__}: {e}"

logger = logging.getLogger("Tensor_Stress")


def run_tensor_stress_test(gpu_info, trial_duration_sec=DEFAULT_TRIAL_DURATION_SEC,
                           trials=DEFAULT_TRIALS, matrix_size=DEFAULT_MATRIX_SIZE):
    result = {"cuda_used": False, "reason": None, "trials": [], "median_tflops": None,
              "tflops_cv": None, "matrix_size": matrix_size, "tf32": ALLOW_TF32,
              "samples": [], "torch_version": getattr(torch, "__version__", None)}

    if gpu_info.get("is_simulated"):
        result["reason"] = "no physical GPU detected (simulated target)"
        return result
    if torch is None:
        result["reason"] = f"torch not importable ({TORCH_IMPORT_ERROR})"
        return result
    if not torch.cuda.is_available():
        result["reason"] = (f"torch {torch.__version__} has no CUDA (CPU-only build?). "
                            "Install the CUDA build of torch; nothing was measured.")
        return result

    device = torch.device(f"cuda:{gpu_info['index']}")
    torch.backends.cuda.matmul.allow_tf32 = ALLOW_TF32
    torch.backends.cudnn.allow_tf32 = ALLOW_TF32
    try:
        a = torch.randn(matrix_size, matrix_size, device=device, dtype=torch.float32)
        b = torch.randn(matrix_size, matrix_size, device=device, dtype=torch.float32)
    except Exception as e:
        result["reason"] = f"CUDA allocation failed: {e}"
        return result

    flops_per_mm = 2.0 * matrix_size ** 3
    for _ in range(WARMUP_ITERS):
        torch.matmul(a, b)
    torch.cuda.synchronize(device)

    sampler = TelemetrySampler(gpu_info, hz=SAMPLE_HZ)
    sampler.start()
    for i in range(trials):
        sampler.label = f"trial{i + 1}"
        start_ev, end_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        iters, t0 = 0, time.perf_counter()
        start_ev.record()
        while time.perf_counter() - t0 < trial_duration_sec:
            for _ in range(10):
                torch.matmul(a, b)
            iters += 10
            torch.cuda.synchronize(device)
        end_ev.record()
        torch.cuda.synchronize(device)
        secs = start_ev.elapsed_time(end_ev) / 1000.0
        tflops = iters * flops_per_mm / secs / 1e12
        result["trials"].append({"trial": i + 1, "iters": iters, "seconds": round(secs, 3), "tflops": round(tflops, 3)})
        logger.info(f"trial {i + 1}/{trials}: {tflops:.2f} TFLOPS ({iters} GEMMs in {secs:.2f}s)")
    result["samples"] = sampler.stop()

    vals = [t["tflops"] for t in result["trials"]]
    result["median_tflops"] = round(statistics.median(vals), 3)
    result["tflops_cv"] = round(statistics.pstdev(vals) / statistics.fmean(vals), 4) if len(vals) > 1 else None
    result["cuda_used"] = True
    del a, b
    torch.cuda.empty_cache()
    return result
