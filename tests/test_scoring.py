"""Run: python tests/test_scoring.py   (no GPU needed; uses synthetic measurement dicts)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.scoring.health_scorer import calculate_health_score
from src.carbon.carbon_calculator import calculate_avoided_carbon

NAME = "NVIDIA GeForce RTX 3070"
BASE = {"gpu_name": NAME, "ecc_supported": False, "ecc_uncorrectable": None, "ecc_note": "ECC not supported",
        "max_sm_clock_mhz": 2100}

def stress(tflops, clock=1575, temp=70, thermal=False, n=30, clock2=None):
    s = [{"temperature_c": temp, "power_watts": 235.0, "power_limit_w": 240.0, "sm_clock_mhz": (clock if i < n // 2 or clock2 is None else clock2),
          "max_sm_clock_mhz": 2100, "thermal_throttle": thermal, "throttle_reasons": 4,
          "label": "trial1" if i < n // 2 else "trial2"} for i in range(n)]
    return {"cuda_used": True, "samples": s, "median_tflops": tflops, "tflops_cv": 0.01,
            "trials": [{"tflops": tflops}] * 3, "reason": None}

# 1. no CUDA -> INVALID, never a score
h = calculate_health_score(BASE, {"cuda_used": False, "reason": "torch has no CUDA", "samples": []})
assert not h["valid"] and h["s_accel"] is None, h
assert calculate_avoided_carbon(h)["c_saved_kg_co2e"] == 0.0

# 2. healthy 3070: ECC n/a -> still valid, weights renormalised, score responds to measured TFLOPS
good = calculate_health_score(BASE, stress(11.8), ref_tflops=11.8)
weak = calculate_health_score(BASE, stress(6.0), ref_tflops=11.8)
assert good["valid"] and "H_v" in good["unavailable"] and abs(good["coverage"] - 0.65) < 1e-6, good
assert weak["s_accel"] < good["s_accel"] - 5, (good["s_accel"], weak["s_accel"])   # no longer a constant

# 3. thermal trouble lowers the score
hot = calculate_health_score(BASE, stress(11.8, temp=90, thermal=True), ref_tflops=11.8)
assert hot["s_accel"] < good["s_accel"], (hot["s_accel"], good["s_accel"])

# 4. no reference at all -> INVALID; healthy-unit record works; power-capped clock is NOT penalised
assert not calculate_health_score(BASE, stress(11.8))["valid"]
b = calculate_health_score(BASE, stress(11.8), baseline_record={"median_tflops": 11.8})
assert b["valid"] and b["factors"]["H_f"] == 1.0 and b["factors"]["H_c"] == 1.0, b
dropping = calculate_health_score(BASE, stress(11.8, clock2=1100), ref_tflops=11.8)   # clock sags between trials
assert dropping["factors"]["H_f"] < 0.75, dropping["factors"]

# 5. carbon: no PoH -> no number; declared PoH -> number
assert calculate_avoided_carbon(good)["c_saved_kg_co2e"] is None
g2 = calculate_health_score(BASE, stress(11.8), poh_hours=14000, poh_source="seller listing", ref_tflops=11.8)
c = calculate_avoided_carbon(g2)
assert c["c_saved_kg_co2e"] and "declared" in c["note"], c
print("all tests passed:", good["s_accel"], weak["s_accel"], hot["s_accel"], c["c_saved_kg_co2e"])
