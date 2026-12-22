"""Composite accelerator health index S_accel (v2). Only measured factors are scored."""
import math
import statistics
import logging
from config import (WEIGHT_VEC, WEIGHT_FREQ, WEIGHT_TEMP, WEIGHT_COMP, MIN_COVERAGE, REQUIRED_FACTORS,
                    ECC_UNCORRECTABLE_THRESHOLD, CRITICAL_TEMP_THRESHOLD_C, THERMAL_THROTTLE_PENALTY,
                    STEADY_CLOCK_MIN_FRACTION)

logger = logging.getLogger("Health_Scorer")
WEIGHTS = {"H_v": WEIGHT_VEC, "H_f": WEIGHT_FREQ, "H_t": WEIGHT_TEMP, "H_c": WEIGHT_COMP}


def _invalid(reasons, extra=None):
    out = {"valid": False, "s_accel": None, "status": "INVALID", "reasons": reasons,
           "factors": {k: None for k in WEIGHTS}, "unavailable": list(WEIGHTS), "coverage": 0.0,
           "max_temperature_c": None, "avg_power_watts": None, "median_tflops": None, "tflops_trials": [],
           "tflops_cv": None, "ref_tflops": None, "poh_hours": None, "poh_source": None, "notes": []}
    out.update(extra or {})
    return out


def calculate_health_score(baseline, stress, poh_hours=None, poh_source=None, ref_tflops=None, baseline_record=None):
    if not stress.get("cuda_used"):
        return _invalid([f"stress test not run: {stress.get('reason')}"], {"poh_hours": poh_hours, "poh_source": poh_source})

    samples = stress["samples"]
    reasons, notes = [], []
    if not samples:
        return _invalid(["no telemetry samples collected"])

    temps = [s["temperature_c"] for s in samples if s.get("temperature_c") is not None]
    powers = [s["power_watts"] for s in samples if s.get("power_watts") is not None]
    clocks = [s["sm_clock_mhz"] for s in samples if s.get("sm_clock_mhz") is not None]
    max_clock = next((s["max_sm_clock_mhz"] for s in samples if s.get("max_sm_clock_mhz")), None) \
        or baseline.get("max_sm_clock_mhz")
    thermal_flags = [s["thermal_throttle"] for s in samples if s.get("thermal_throttle") is not None]

    f = {}
    # H_v: memory / ECC integrity, only when ECC exists and is enabled
    if baseline.get("ecc_supported") and baseline.get("ecc_uncorrectable") is not None:
        f["H_v"] = max(0.0, 1.0 - baseline["ecc_uncorrectable"] / ECC_UNCORRECTABLE_THRESHOLD)
    else:
        f["H_v"] = None
        notes.append(f"H_v n/a: {baseline.get('ecc_note') or 'ECC unavailable'}")

    # H_f: sustained-clock stability = lowest / highest per-trial median SM clock under load.
    # NOT clock/max-boost: power-limited cards (RTX 3070 at 240 W) sit far below max boost while healthy.
    load = [x for x in samples if x.get("sm_clock_mhz") and max_clock and x["sm_clock_mhz"] >= STEADY_CLOCK_MIN_FRACTION * max_clock]
    per_trial = {}
    for x in load:
        per_trial.setdefault(x.get("label"), []).append(x["sm_clock_mhz"])
    # drop the first 2 s-equivalent ramp: use trials as given but ignore ramp samples already filtered above
    meds = [statistics.median(v) for v in per_trial.values() if len(v) >= 5]
    if len(meds) >= 2:
        f["H_f"] = min(meds) / max(meds)
        notes.append(f"sustained clock per trial (MHz): {[round(m) for m in meds]}; max boost {max_clock}")
    else:
        f["H_f"] = None
        notes.append("H_f n/a: need >=2 trials with load samples")
    flags = [x["throttle_reasons"] for x in samples if x.get("throttle_reasons") is not None and x.get("power_watts") and x["power_watts"] > 0.5 * (x.get("power_limit_w") or 1e9)]
    if flags:
        cap = sum(bool(r & 0x4) for r in flags) / len(flags)
        notes.append(f"power-cap active in {cap:.0%} of loaded samples (normal; limits clocks, not a fault)")

    # H_t: thermal behaviour = (1 - fraction of samples above critical temp) * (1 - penalty * thermal-throttle fraction)
    # Heuristic, not calibrated against failure data.
    if temps:
        over = sum(t > CRITICAL_TEMP_THRESHOLD_C for t in temps) / len(temps)
        thr = (sum(thermal_flags) / len(thermal_flags)) if thermal_flags else 0.0
        f["H_t"] = max(0.0, 1.0 - over) * (1.0 - THERMAL_THROTTLE_PENALTY * thr)
        if not thermal_flags:
            notes.append("throttle reasons not readable; H_t uses temperature only")
    else:
        f["H_t"] = None
        notes.append("H_t n/a: temperature not readable")

    # H_c: measured GEMM TFLOPS vs a reference measured the same way (healthy same-model unit) or declared
    ref, ref_src = ref_tflops, "declared (--ref-tflops)" if ref_tflops else None
    if ref is None and baseline_record:
        ref, ref_src = baseline_record.get("median_tflops"), "healthy-unit record"
    if stress.get("median_tflops") and ref:
        f["H_c"] = min(1.0, stress["median_tflops"] / ref)
        notes.append(f"H_c reference {ref} TFLOPS from {ref_src}")
    else:
        f["H_c"] = None
        notes.append("H_c n/a: no reference. Use --baseline-json <record of a healthy same-model GPU> or --ref-tflops")

    avail = {k: v for k, v in f.items() if v is not None}
    coverage = sum(WEIGHTS[k] for k in avail)
    missing_req = [k for k in REQUIRED_FACTORS if f.get(k) is None]
    if missing_req:
        reasons.append(f"required factors not measured: {', '.join(missing_req)}")
    if coverage < MIN_COVERAGE:
        reasons.append(f"coverage {coverage:.2f} below minimum {MIN_COVERAGE}")
    if stress.get("tflops_cv") is not None and stress["tflops_cv"] > 0.10:
        notes.append(f"trial TFLOPS spread is high (CV {stress['tflops_cv']:.1%}); results unstable")

    base = {"factors": {k: (None if v is None else round(v, 4)) for k, v in f.items()},
            "unavailable": [k for k, v in f.items() if v is None], "coverage": round(coverage, 3),
            "max_temperature_c": round(max(temps), 1) if temps else None,
            "avg_power_watts": round(statistics.fmean(powers), 1) if powers else None,
            "median_tflops": stress.get("median_tflops"), "tflops_trials": [t["tflops"] for t in stress["trials"]],
            "tflops_cv": stress.get("tflops_cv"), "ref_tflops": ref,
            "poh_hours": poh_hours, "poh_source": poh_source, "notes": notes}
    if reasons:
        base.update({"valid": False, "s_accel": None, "status": "INVALID", "reasons": reasons})
        return base

    s = sum(WEIGHTS[k] * v for k, v in avail.items()) / coverage * 100.0
    s = round(s, 2)
    status = "EXCELLENT" if s >= 90 else "GOOD" if s >= 75 else "MAINTENANCE REQUIRED" if s >= 55 else "RECYCLE"
    if base["unavailable"]:
        status += " (PARTIAL: " + ", ".join(base["unavailable"]) + " n/a)"
    base.update({"valid": True, "s_accel": s, "status": status, "reasons": []})
    logger.info(f"S_accel={s} coverage={coverage:.2f} factors={base['factors']}")
    return base
