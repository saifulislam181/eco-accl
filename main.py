"""EcoAccel-ITAD v2 pipeline. Exit code 0 = valid measurement, 2 = INVALID (nothing credible measured)."""
import sys
import json
import time
import argparse
import logging
import platform

from config import (DEFAULT_TRIAL_DURATION_SEC, DEFAULT_TRIALS, DEFAULT_MATRIX_SIZE, DEFAULT_OUTPUT_DIR)
from src.telemetry.gpu_detection import detect_gpus
from src.telemetry.telemetry_extractor import extract_telemetry, pynvml, PYNVML_AVAILABLE
from src.stress.tensor_stress_test import run_tensor_stress_test
from src.scoring.health_scorer import calculate_health_score
from src.carbon.carbon_calculator import calculate_avoided_carbon
from src.reporting.pdf_generator import generate_pdf_report, record_digest

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
log = logging.getLogger("Main_Pipeline")


def run(args):
    if args.poh is not None and not args.poh_source:
        log.error("--poh needs --poh-source (an invented number would be a fabricated input)")
        return 3
    gpus = detect_gpus()
    target = gpus[0]
    if target.get("is_simulated"):
        log.error("No physical NVIDIA GPU / NVML. The run is INVALID (no simulated certificates in v2).")
    log.info(f"[1/5] Target: {target['name']} (index {target['index']})")

    baseline = extract_telemetry(target)
    log.info(f"[2/5] Baseline temp={baseline.get('temperature_c')} C power={baseline.get('power_watts')} W "
             f"ecc={baseline.get('ecc_note')} errors={baseline.get('errors')}")

    stress = run_tensor_stress_test(target, args.duration, args.trials, args.matrix)
    log.info(f"[3/5] Stress: cuda_used={stress['cuda_used']} median_tflops={stress['median_tflops']} "
             f"reason={stress['reason']}")

    base_rec = None
    if args.baseline_json:
        br = json.load(open(args.baseline_json, encoding="utf-8"))
        if br["gpu"]["name"] != target["name"] or not br["health"].get("median_tflops"):
            log.error("baseline record is for a different GPU model or has no TFLOPS; ignoring it")
        else:
            base_rec = {"median_tflops": br["health"]["median_tflops"]}
    health = calculate_health_score(baseline, stress, args.poh, args.poh_source, args.ref_tflops, base_rec)
    carbon = calculate_avoided_carbon(health)
    log.info(f"[4/5] valid={health['valid']} S_accel={health['s_accel']} status={health['status']} "
             f"C_saved={carbon['c_saved_kg_co2e']} ({carbon['note']})")

    env = {"python": platform.python_version(), "os": platform.platform(), "torch": stress.get("torch_version"),
           "driver": None}
    if PYNVML_AVAILABLE and target.get("handle") is not None:
        try:
            d = pynvml.nvmlSystemGetDriverVersion()
            env["driver"] = d.decode() if isinstance(d, bytes) else d
        except Exception:
            pass
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    record = {"issued_utc": stamp, "gpu": {"name": target["name"], "index": target["index"]},
              "environment": env, "args": vars(args), "baseline": baseline,
              "stress": {k: v for k, v in stress.items() if k != "samples"},
              "samples": stress["samples"], "health": health, "carbon": carbon}
    record["digest_sha256"] = record_digest({k: v for k, v in record.items() if k != "digest_sha256"})

    out = args.out_dir.rstrip("/\\")
    json_path = f"{out}/ecoaccel_record_{stamp}.json"
    import os
    os.makedirs(out, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=1, default=str)
    pdf_path = generate_pdf_report(record, f"{out}/ecoaccel_{'certificate' if health['valid'] else 'INVALID'}_{stamp}.pdf")
    log.info(f"[5/5] Record: {json_path}\n      PDF: {pdf_path}\n      Digest: {record['digest_sha256']}")
    return 0 if health["valid"] else 2


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=DEFAULT_TRIAL_DURATION_SEC, help="seconds per trial")
    ap.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    ap.add_argument("--matrix", type=int, default=DEFAULT_MATRIX_SIZE)
    ap.add_argument("--ref-tflops", type=float, default=None, help="declared reference FP32 TFLOPS for this model")
    ap.add_argument("--baseline-json", default=None, help="record JSON from a healthy unit of the same model (H_c reference)")
    ap.add_argument("--poh", type=float, default=None, help="power-on hours from the asset record (declared)")
    ap.add_argument("--poh-source", default=None, help="REQUIRED with --poh: where the figure came from")
    ap.add_argument("--out-dir", default=DEFAULT_OUTPUT_DIR)
    sys.exit(run(ap.parse_args()))
