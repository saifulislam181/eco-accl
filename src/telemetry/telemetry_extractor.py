"""NVML telemetry. Unavailable readings are None (never a made-up default) and listed in 'errors'."""
import time
import logging
import threading

try:
    import pynvml                      # module provided by the nvidia-ml-py package
    PYNVML_AVAILABLE = True
except ImportError:
    try:
        import nvidia_ml_py as pynvml
        PYNVML_AVAILABLE = True
    except ImportError:
        pynvml = None
        PYNVML_AVAILABLE = False

logger = logging.getLogger("Telemetry_Extractor")

# NVML clock-throttle reason bit masks (stable values)
_THROTTLE_SW_POWER_CAP = 0x4
_THROTTLE_HW_SLOWDOWN = 0x8
_THROTTLE_SW_THERMAL = 0x20
_THROTTLE_HW_THERMAL = 0x40
_THROTTLE_HW_POWER_BRAKE = 0x80
THERMAL_MASK = _THROTTLE_SW_THERMAL | _THROTTLE_HW_THERMAL


def _try(errors, label, fn):
    try:
        return fn()
    except Exception as e:                       # NVML raises NVMLError_* subclasses
        errors.append(f"{label}: {type(e).__name__}")
        return None


def _throttle_reasons(handle):
    for name in ("nvmlDeviceGetCurrentClocksEventReasons", "nvmlDeviceGetCurrentClocksThrottleReasons"):
        fn = getattr(pynvml, name, None)
        if fn:
            return int(fn(handle))
    raise RuntimeError("no throttle-reason API")


def read_ecc(handle):
    """Return (supported_and_enabled: bool, uncorrectable: int|None, note: str)."""
    try:
        current, _pending = pynvml.nvmlDeviceGetEccMode(handle)
    except Exception as e:
        return False, None, f"ECC not supported ({type(e).__name__})"
    if not current:
        return False, None, "ECC supported but disabled"
    try:
        n = pynvml.nvmlDeviceGetTotalEccErrors(handle, pynvml.NVML_MEMORY_ERROR_TYPE_UNCORRECTED,
                                               pynvml.NVML_AGGREGATE_ECC)
        return True, int(n), "ECC enabled"
    except Exception as e:
        return False, None, f"ECC counter unreadable ({type(e).__name__})"


def extract_telemetry(gpu_info):
    t = {"timestamp": time.time(), "gpu_name": gpu_info.get("name"), "gpu_index": gpu_info.get("index"),
         "is_simulated": bool(gpu_info.get("is_simulated")), "errors": []}
    keys = ("temperature_c", "power_watts", "power_limit_w", "sm_clock_mhz", "max_sm_clock_mhz",
            "throttle_reasons", "thermal_throttle", "ecc_supported", "ecc_uncorrectable", "ecc_note")
    if t["is_simulated"] or not PYNVML_AVAILABLE or gpu_info.get("handle") is None:
        t.update({k: None for k in keys})
        t["errors"].append("no NVML access")
        return t

    h, e = gpu_info["handle"], t["errors"]
    t["temperature_c"] = _try(e, "temperature", lambda: float(pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)))
    t["power_watts"] = _try(e, "power", lambda: pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0)
    t["power_limit_w"] = _try(e, "power_limit", lambda: pynvml.nvmlDeviceGetEnforcedPowerLimit(h) / 1000.0)
    t["sm_clock_mhz"] = _try(e, "sm_clock", lambda: int(pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)))
    t["max_sm_clock_mhz"] = _try(e, "max_sm_clock", lambda: int(pynvml.nvmlDeviceGetMaxClockInfo(h, pynvml.NVML_CLOCK_SM)))
    r = _try(e, "throttle", lambda: _throttle_reasons(h))
    t["throttle_reasons"] = r
    t["thermal_throttle"] = None if r is None else bool(r & THERMAL_MASK)
    sup, n, note = read_ecc(h)
    t["ecc_supported"], t["ecc_uncorrectable"], t["ecc_note"] = sup, n, note
    return t


class TelemetrySampler:
    """Background sampler so telemetry is not tied to the GEMM loop."""
    def __init__(self, gpu_info, hz=10.0):
        self.gpu_info, self.dt, self.samples = gpu_info, 1.0 / hz, []
        self._stop, self._thr, self.label = threading.Event(), None, None

    def _run(self):
        while not self._stop.is_set():
            s = extract_telemetry(self.gpu_info)
            s["label"] = self.label
            self.samples.append(s)
            time.sleep(self.dt)

    def start(self):
        self._thr = threading.Thread(target=self._run, daemon=True)
        self._thr.start()

    def stop(self):
        self._stop.set()
        if self._thr:
            self._thr.join()
        return self.samples
