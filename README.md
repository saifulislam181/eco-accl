# eco-accl v2 (EcoAccel-ITAD)

Scope 3 carbon accounting and health scoring for second-life GPUs. **v2 never scores fabricated telemetry.**

## What changed from v1 (validity fixes)
- CPU-only torch or no NVML -> run is INVALID (exit code 2), no certificate. v1 silently simulated temperature/power/clock.
- H_c is measured (median FP32 GEMM TFLOPS over repeated trials) against a reference from a healthy same-model unit (`--baseline-json`) or a declared `--ref-tflops`. No built-in vendor-peak default (v2.0 had one: it scored a healthy power-limited 3070 at 0.58).
- H_f is clock stability across trials, not clock/max-boost (power-limited cards run far below boost while healthy).
- `--poh` requires `--poh-source`.
- ECC: scored only if supported and enabled. On an RTX 3070 it is not, so H_v = n/a and the other weights are renormalised.
- Power-on hours are not available from NVML. Pass `--poh` (declared, from the asset record). Without it no carbon credit is computed.
- H_t redefined (overtemperature fraction x thermal-throttle fraction). Update the paper equation to match.
- The digest is the SHA-256 of the full JSON measurement record (saved next to the PDF), not of name+score+time.

## Run (Windows PowerShell)
    python -m venv venv
    venv\Scripts\activate
    nvidia-smi                      # note "CUDA Version"
    pip install torch --index-url https://download.pytorch.org/whl/cu128     # pick the cuXXX that matches your driver
    pip install -r requirements.txt
    python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"   # must print +cu... True
    python main.py                                   # no reference -> INVALID by design
    python main.py --ref-tflops 11.8                 # declared reference (self-referencing if it is your own card!)
    python main.py --baseline-json output\\ecoaccel_record_XXXX.json   # reference = healthy unit of the same model
    python tests/test_scoring.py    # no GPU needed

Options: `--duration` (s per trial, default 6) `--trials` (default 3) `--matrix` `--ref-tflops` `--out-dir`.

## Before you quote results
- A reference measured on the SAME card makes H_c = 1.0 by construction. A meaningful H_c needs a different, known-healthy unit of the same model.
- Run 5-10 times with the card cool/warm, record power plan and driver; report mean and spread.
- The score is a heuristic. It is not validated against failure data.
- C_embodied = 650 kg is a representative baseline, not a published figure.

## records/

The two runs reported in the paper. Run A (`ecoaccel_record_20261222T015100Z.json`) was produced by v2.0 code, which scored compute against an assumed vendor-peak reference; that method is superseded and its score and carbon figure are not valid results. The v2.0 code itself is not in this repository. Run B (`ecoaccel_record_20261222T015737Z.json`, with its PDF) is from v2.1 and is correctly marked INVALID because no healthy same-model reference exists.
