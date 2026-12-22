import logging
from config import (BASE_EMBODIED_CARBON_KG, DEFAULT_REFURB_EFFICIENCY_GAMMA, MAX_POH_HOURS,
                    MIN_HEALTH_THRESHOLD_THETA, TARGET_LIFESPAN_EXT_YEARS)

logger = logging.getLogger("Carbon_Calculator")


def calculate_avoided_carbon(health, embodied_base=BASE_EMBODIED_CARBON_KG,
                             refurb_efficiency=DEFAULT_REFURB_EFFICIENCY_GAMMA):
    """C_saved = C_embodied * S * R_life * gamma. R_life needs power-on hours, which NVML does not provide:
    it must be declared by the user. Without it, no credit is computed."""
    out = {"embodied_base_kg": embodied_base, "gamma": refurb_efficiency, "c_saved_kg_co2e": None,
           "r_life": None, "lifecycle_extension_years": None, "note": None}
    if not health.get("valid"):
        out.update({"c_saved_kg_co2e": 0.0, "note": "no credit: health result INVALID"})
        return out
    poh = health.get("poh_hours")
    s = health["s_accel"] / 100.0
    if s < MIN_HEALTH_THRESHOLD_THETA:
        out.update({"c_saved_kg_co2e": 0.0, "lifecycle_extension_years": 0.0,
                    "note": f"health {s:.2f} below threshold {MIN_HEALTH_THRESHOLD_THETA}"})
        return out
    out["lifecycle_extension_years"] = round(s * TARGET_LIFESPAN_EXT_YEARS, 2)
    if poh is None:
        out["note"] = "credit unavailable: power-on hours not declared (use --poh from the asset record)"
        return out
    r_life = max(0.0, 1.0 - poh / MAX_POH_HOURS)
    out["r_life"] = round(r_life, 3)
    out["c_saved_kg_co2e"] = round(embodied_base * s * r_life * refurb_efficiency, 2)
    out["note"] = f"PoH {poh} h is declared, not measured ({health.get('poh_source') or 'unspecified source'})"
    return out
