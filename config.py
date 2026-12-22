"""EcoAccel-ITAD central configuration (v2).

CHANGES vs v1 (each one fixes a validity problem found on 2026-12-22):
  * No simulated/fabricated telemetry is ever scored. If CUDA or NVML is unavailable the run is INVALID.
  * H_c is a real measured value (median GEMM TFLOPS / reference from a healthy same-model unit), no longer a constant 1.0.
  * ECC is scored only when the GPU actually supports and enables it (RTX 3070 does not) -> H_v is "n/a"
    and the weights of the remaining factors are renormalised. It is never silently 1.0.
  * Power-on hours are NOT readable from NVML. They are an explicit, declared input (--poh); without it the
    carbon credit is reported as unavailable. The old hard-coded 14000 h is gone.
  * H_t is redefined (fraction of samples above the critical temperature, plus thermal-throttle fraction);
    the old formula divided seconds by hours. The paper's Eq. for H_t must be updated to match.
  * Stress test: longer, repeated trials, sampled in a background thread.
"""

# ---- Stress harness ----
DEFAULT_TRIAL_DURATION_SEC = 6.0    # seconds of GEMM per trial
DEFAULT_TRIALS = 3                  # repeat for a median and a spread
DEFAULT_MATRIX_SIZE = 4096          # FP32 4096^3 GEMM (3 matrices = ~200 MB)
WARMUP_ITERS = 10
SAMPLE_HZ = 10.0
ALLOW_TF32 = False                  # keep strict FP32 so TFLOPS are comparable across cards

# ---- Scoring weights (sum = 1.0). Missing factors are dropped and the rest renormalised. ----
WEIGHT_VEC = 0.35   # memory / ECC integrity (H_v)
WEIGHT_FREQ = 0.20  # boost clock retention (H_f)
WEIGHT_TEMP = 0.20  # thermal behaviour under load (H_t)
WEIGHT_COMP = 0.25  # compute yield vs reference (H_c)
MIN_COVERAGE = 0.60       # share of weight that must be measurable, else INVALID
REQUIRED_FACTORS = ("H_f", "H_c")   # a certificate needs at least these two measured

# ---- Thresholds ----
ECC_UNCORRECTABLE_THRESHOLD = 10
CRITICAL_TEMP_THRESHOLD_C = 85.0
THERMAL_THROTTLE_PENALTY = 0.5      # H_t multiplier reduction at 100% thermal-throttled samples
MIN_HEALTH_THRESHOLD_THETA = 0.55

# ---- Reference throughput ----
# H_c needs a reference measured the same way: a record (JSON) from a known-healthy unit of the SAME model
# (--baseline-json), or an explicitly declared number (--ref-tflops). There is no built-in default: the vendor
# peak is unreachable on power-limited cards (RTX 3070: 11.8 measured vs 20.3 peak, while healthy).
STEADY_CLOCK_MIN_FRACTION = 0.5   # samples below this share of max clock are idle/ramp, not load

# ---- Scope 3 carbon parameters ----
BASE_EMBODIED_CARBON_KG = 650.0     # representative baseline, NOT a verbatim published figure; state this in the paper
DEFAULT_REFURB_EFFICIENCY_GAMMA = 0.72
MAX_POH_HOURS = 35000.0
TARGET_LIFESPAN_EXT_YEARS = 2.0

DEFAULT_OUTPUT_DIR = "output"
