"""100% Uncontaminated Structured Reasoning & Custom-Protocol Dataset for Real LLM Fine-Tuning.

Why not La Fontaine or Wikipedia?
Pre-trained LLMs like Qwen2.5-0.5B/1.5B already memorized public classic literature.
Here we synthesize a strictly novel **Orbital-Relay Dispatch Protocol (ORDP-v9)** with:
  - Novel synthetic sector codes, telemetry metrics, and multi-rule deterministic routing.
  - Strict custom output schema that base Qwen2.5 has NEVER seen (0% zero-shot exact match!).
  - Deterministic train / held-out test split with ZERO overlap.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import List, Tuple

SECTORS = [
    ("KESTREL", "NORTH", 3),
    ("VORTEX", "SOUTH", 7),
    ("HELIOS", "EAST", 5),
    ("DRACO", "WEST", 2),
    ("ORION", "CORE", 9),
    ("LYRA", "NORTH", 4),
    ("CYGNUS", "SOUTH", 6),
    ("ANTARES", "EAST", 8),
]

ANOMALIES = [
    ("THERMAL_SPIKE", "COOLANT_FLUSH", 2),
    ("FLUX_DRIFT", "PHASE_LOCK", 3),
    ("ORBIT_DECAY", "THRUST_PULSE", 4),
    ("COMMS_ECHO", "FREQ_HOP", 1),
    ("SHIELD_SAG", "GRID_REROUTE", 3),
    ("GYRO_SLIP", "TORQUE_ZERO", 2),
]

ZONES = {
    "NORTH": "Z1",
    "SOUTH": "Z2",
    "EAST": "Z3",
    "WEST": "Z4",
    "CORE": "Z0",
}


@dataclass(frozen=True)
class ProtocolExample:
    prompt: str
    completion: str


def _make_example(rng: random.Random) -> ProtocolExample:
    sec_name, region, sec_code = rng.choice(SECTORS)
    anom_name, action_name, sev_mult = rng.choice(ANOMALIES)
    intensity = rng.randint(1, 9)
    backup_flag = rng.choice(["YES", "NO"])

    # Deterministic multi-step novel rule (impossible to guess zero-shot!):
    # risk_score = intensity * sev_mult + sec_code + (5 if backup_flag == "NO" else 0)
    risk_score = intensity * sev_mult + sec_code + (5 if backup_flag == "NO" else 0)
    if risk_score >= 30:
        tier = "OMEGA"
    elif risk_score >= 18:
        tier = "DELTA"
    else:
        tier = "SIGMA"

    # Novel checksum token: (risk_score * 7 + sec_code) % 97
    checksum = (risk_score * 7 + sec_code) % 97
    zone = ZONES[region]

    prompt = (
        f"[ORDP-v9 REPORT]\n"
        f"SECTOR={sec_name} | REGION={region} | ANOMALY={anom_name} | "
        f"INTENSITY={intensity} | BACKUP={backup_flag}\n"
        f"[DISPATCH]\n"
    )
    completion = (
        f"ZONE::{zone} >> TIER::{tier} >> ACTION::{action_name} >> "
        f"SCORE::{risk_score:02d} >> CHK::{checksum:02d} <<END>>"
    )
    return ProtocolExample(prompt=prompt, completion=completion)


def build_protocol_splits(
    num_train: int = 600,
    num_val: int = 80,
    seed: int = 2026,
) -> Tuple[List[ProtocolExample], List[ProtocolExample]]:
    """Build strictly disjoint train and held-out validation splits."""
    rng = random.Random(seed)
    seen = set()
    all_examples: List[ProtocolExample] = []

    while len(all_examples) < num_train + num_val:
        ex = _make_example(rng)
        if ex.prompt not in seen:
            seen.add(ex.prompt)
            all_examples.append(ex)

    return all_examples[:num_train], all_examples[num_train:]
