#!/usr/bin/env python3
"""
Project Armstrong — Proof-2 Real-Weight & Synthetic Packed Checkpoint Verification.

Evaluates a physically pruned Project Armstrong checkpoint (loaded via
`CorticalSubstrate.from_pruned_checkpoint`) or a fast CPU `--synthetic`
`SyntheticQwen36MoE` end-to-end CHAP -> CheckpointSurgicalPacker -> reload round-trip
across three strictly separated evaluation arms:
  1. `unpruned_base`            (optional in real mode via `--base-model-dir`; always run in `--synthetic`)
  2. `closed_book_pruned`       (`ghost_interrupts=False`, excised experts, no MCP tools)
  3. `neuromorphic_tool_pruned` (`ghost_interrupts=True` + `use_cache=True` +
                                 `ThalamusSensoryGate(enable_prefill_skip=True)` via `ArmstrongLiveDecoder`)

Anti-Leakage & Benchmark Hygiene Invariants:
  - Physical-newline JSONL parsing (`open(..., newline="\\n")`, stripping only `\\r\\n`).
  - Strictly rejects `CALIBRATION_SEED = 1969` for both `--seed` and `--threshold-calibration-seed`,
    and rejects `--threshold-calibration-seed == --seed`.
  - Populates `HippoRagMemory` ONLY from a static, independently authored encyclopedia table
    (`INDEPENDENT_ENCYCLOPEDIA_CORPUS`) or an external `--corpus-jsonl` file — NEVER from eval prompts.
  - Runs an example-level normalized overlap audit (`verify_zero_split_overlap`) across
    `chap_calibration`, `threshold_calibration`, `proof2_eval`, and the HippoRAG corpus,
    raising `ValueError` immediately on any non-zero overlap.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import torch
import torch.nn as nn

# Ensure local src/ is importable if invoked directly without PYTHONPATH
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from armstrong.cerebellum.mcp_hot_registry import McpHotToolRegistry, Z3_RESERVED
from armstrong.config import ArmstrongConfig, ChapSurgeryConfig, SubstrateConfig
from armstrong.cortex.chap_surgery import BrodmannLaminarMask, ChapSaliencyProfiler
from armstrong.cortex.packer import CheckpointSurgicalPacker
from armstrong.cortex.substrate import CorticalSubstrate, SyntheticQwen36MoE
from armstrong.memory.hipporag_graph import HippoRagMemory, KnowledgeTriple
from armstrong.memory.titans_adapter import TitansSurpriseMemory
from armstrong.runtime.live_decoder import (
    ArmstrongLiveDecoder,
    LiveDecodeResult,
    ToolArgExtractor,
    ToolCallSpec,
)
from armstrong.subcortical.acc_ghost_monitor import AccGhostMonitor, AlarmKind
from armstrong.subcortical.mtp_free_energy import MtpFreeEnergyMonitor
from armstrong.subcortical.roc_calibration import (
    CALIBRATION_SEED,
    DEFAULT_EVAL_SEED,
    GhostAurocCalibrator,
    apply_calibrated_thresholds,
    build_sentinel_ghost_thresholds,
    validate_eval_seed,
)
from armstrong.subcortical.thalamus_gate import ThalamusSensoryGate

DEFAULT_THRESHOLD_CAL_SEED = 2028
DEFAULT_SENTINEL_CAL_SEED = 2026


# =============================================================================
# 1. Physical-Newline JSONL Parsing & Atomic JSON Output
# =============================================================================


def _read_jsonl_physical(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """
    Reads a JSONL file using physical newline iteration (`newline='\\n'`), stripping only
    trailing `\\r\\n` rather than `str.splitlines()` (which splits Unicode U+2028/U+2029).
    Raises `ValueError` with file path and 1-indexed line number on any malformed line.
    """
    file_path = Path(path)
    records: List[Dict[str, Any]] = []
    with open(file_path, "r", encoding="utf-8", newline="\n") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.rstrip("\r\n")
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Malformed JSONL in {file_path} at line {lineno}: {exc}"
                ) from exc
            if not isinstance(obj, dict):
                raise ValueError(
                    f"Malformed JSONL in {file_path} at line {lineno}: "
                    f"expected JSON object, got {type(obj).__name__}"
                )
            records.append(obj)
    return records


def atomic_write_json(path: Union[str, Path], payload: Dict[str, Any]) -> Path:
    """Atomically writes JSON using `tempfile.mkstemp` + `flush` + `os.fsync` + `os.replace`."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(out_path.parent),
        prefix=f".{out_path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return out_path


# =============================================================================
# 2. Strict Seed Validation & Independent Reference Encyclopedia Corpus
# =============================================================================


def validate_proof2_seeds(eval_seed: int, threshold_calibration_seed: int) -> None:
    """
    Enforces strict anti-leakage seed hygiene:
      - Neither `--seed` nor `--threshold-calibration-seed` may equal `CALIBRATION_SEED` (1969).
      - `--threshold-calibration-seed` must be strictly distinct from `--seed`.
    """
    validate_eval_seed(int(eval_seed))
    validate_eval_seed(int(threshold_calibration_seed))
    if int(eval_seed) == int(threshold_calibration_seed):
        raise ValueError(
            f"Threshold calibration seed ({threshold_calibration_seed}) must be strictly "
            f"disjoint from evaluation seed ({eval_seed}) to prevent threshold overfitting."
        )


# Independently authored general-knowledge reference encyclopedia table (>= 24 entries;
# 60 entries total spanning aerospace, computing, astronomy, history, civil engineering,
# and physics, partitioned into strictly disjoint entity subsets plus pure unqueried distractors).
INDEPENDENT_ENCYCLOPEDIA_CORPUS: Tuple[Dict[str, str], ...] = (
    # --- Pool A: Proof-2 Eval entity subset (indices 0..19) ---
    {
        "entry_id": "enc_001",
        "pool": "eval",
        "domain": "aerospace",
        "subject": "Voyager 1",
        "relation": "launch_year",
        "obj": "1977",
        "passage": "Voyager 1 departed Cape Canaveral in 1977 aboard a Titan IIIE launch vehicle to conduct flybys of Jupiter and Saturn before entering interstellar space.",
    },
    {
        "entry_id": "enc_002",
        "pool": "eval",
        "domain": "aerospace",
        "subject": "Apollo 11 Guidance Computer",
        "relation": "clock_frequency",
        "obj": "2.048 MHz",
        "passage": "Built by the MIT Instrumentation Laboratory and Raytheon, the Apollo 11 Guidance Computer operated its core rope logic at a master clock frequency of 2.048 MHz.",
    },
    {
        "entry_id": "enc_003",
        "pool": "eval",
        "domain": "aerospace",
        "subject": "Bell X-1",
        "relation": "supersonic_pilot",
        "obj": "Chuck Yeager",
        "passage": "Rocket-powered research aircraft Bell X-1 exceeded Mach 1 in level flight on October 14, 1947 with test pilot Chuck Yeager at the controls.",
    },
    {
        "entry_id": "enc_004",
        "pool": "eval",
        "domain": "computing",
        "subject": "ENIAC",
        "relation": "completion_year",
        "obj": "1945",
        "passage": "Constructed at the University of Pennsylvania Moore School, the Electronic Numerical Integrator and Computer known as ENIAC was completed in 1945.",
    },
    {
        "entry_id": "enc_005",
        "pool": "eval",
        "domain": "computing",
        "subject": "COBOL",
        "relation": "pioneering_advisor",
        "obj": "Grace Hopper",
        "passage": "The business data-processing language COBOL drew heavily from FLOW-MATIC under the technical guidance of pioneering advisor Grace Hopper.",
    },
    {
        "entry_id": "enc_006",
        "pool": "eval",
        "domain": "computing",
        "subject": "Intel 4004",
        "relation": "transistor_count",
        "obj": "2300 transistors",
        "passage": "Released commercially in November 1971, the 4-bit Intel 4004 microprocessor integrated 2300 transistors on a single silicon die.",
    },
    {
        "entry_id": "enc_007",
        "pool": "eval",
        "domain": "astronomy",
        "subject": "Ceres",
        "relation": "discoverer",
        "obj": "Giuseppe Piazzi",
        "passage": "Observing from the Palermo Astronomical Observatory in January 1801, Italian astronomer Giuseppe Piazzi first cataloged the dwarf planet Ceres.",
    },
    {
        "entry_id": "enc_008",
        "pool": "eval",
        "domain": "astronomy",
        "subject": "Crab Nebula",
        "relation": "messier_number",
        "obj": "M1",
        "passage": "Originating from the historical supernova recorded in 1054 CE, the Crab Nebula occupies the opening entry M1 in Charles Messier's astronomical catalog.",
    },
    {
        "entry_id": "enc_009",
        "pool": "eval",
        "domain": "astronomy",
        "subject": "Ganymede",
        "relation": "host_planet",
        "obj": "Jupiter",
        "passage": "Larger in diameter than Mercury and possessing an intrinsic magnetic field, Ganymede is the most massive natural satellite orbiting Jupiter.",
    },
    {
        "entry_id": "enc_010",
        "pool": "eval",
        "domain": "astronomy",
        "subject": "Arecibo Observatory",
        "relation": "location_territory",
        "obj": "Puerto Rico",
        "passage": "For over five decades, the 305-meter spherical radio dish of Arecibo Observatory operated inside a natural karst sinkhole in Puerto Rico.",
    },
    {
        "entry_id": "enc_011",
        "pool": "eval",
        "domain": "history",
        "subject": "Magna Carta",
        "relation": "sealing_year",
        "obj": "1215",
        "passage": "Negotiated along the River Thames at Runnymede, the royal charter Magna Carta received the seal of King John of England in 1215.",
    },
    {
        "entry_id": "enc_012",
        "pool": "eval",
        "domain": "history",
        "subject": "Rosetta Stone",
        "relation": "decipherer",
        "obj": "Jean-Francois Champollion",
        "passage": "Using its trilingual decree of Ptolemy V, French philologist Jean-Francois Champollion announced the breakthrough decipherment of the Rosetta Stone in 1822.",
    },
    {
        "entry_id": "enc_013",
        "pool": "eval",
        "domain": "history",
        "subject": "Peace of Westphalia",
        "relation": "conclusion_year",
        "obj": "1648",
        "passage": "Concluding the Thirty Years' War across central Europe, the diplomatic treaties of the Peace of Westphalia were finalized in 1648.",
    },
    {
        "entry_id": "enc_014",
        "pool": "eval",
        "domain": "civil_engineering",
        "subject": "Akashi Kaikyo Bridge",
        "relation": "central_span_length",
        "obj": "1991 meters",
        "passage": "Crossing the busy shipping lane between Kobe and Awaji Island, the suspension structure Akashi Kaikyo Bridge carries a central span length of 1991 meters.",
    },
    {
        "entry_id": "enc_015",
        "pool": "eval",
        "domain": "civil_engineering",
        "subject": "Gotthard Base Tunnel",
        "relation": "route_length",
        "obj": "57.1 kilometers",
        "passage": "Opened beneath the Swiss Alps in 2016, the twin-bore rail corridor Gotthard Base Tunnel extends for a total route length of 57.1 kilometers.",
    },
    {
        "entry_id": "enc_016",
        "pool": "eval",
        "domain": "civil_engineering",
        "subject": "Hoover Dam",
        "relation": "impounded_river",
        "obj": "Colorado River",
        "passage": "Constructed in Black Canyon between Nevada and Arizona during the Great Depression, Hoover Dam impounds the waters of the Colorado River.",
    },
    {
        "entry_id": "enc_017",
        "pool": "eval",
        "domain": "civil_engineering",
        "subject": "Millau Viaduct",
        "relation": "structural_engineer",
        "obj": "Michel Virlogeux",
        "passage": "Spanning the Tarn gorge in southern France, the cable-stayed Millau Viaduct was conceived by structural engineer Michel Virlogeux with architect Norman Foster.",
    },
    {
        "entry_id": "enc_018",
        "pool": "eval",
        "domain": "physics",
        "subject": "Stern-Gerlach Experiment",
        "relation": "performance_year",
        "obj": "1922",
        "passage": "Deflecting silver atoms through an inhomogeneous magnetic field in Frankfurt, the Stern-Gerlach Experiment demonstrated spatial quantization in 1922.",
    },
    {
        "entry_id": "enc_019",
        "pool": "eval",
        "domain": "physics",
        "subject": "Cherenkov Radiation",
        "relation": "discoverer",
        "obj": "Pavel Cherenkov",
        "passage": "Emitted when a charged particle travels faster than phase velocity of light in a dielectric medium, Cherenkov Radiation was experimentally identified by Pavel Cherenkov.",
    },
    {
        "entry_id": "enc_020",
        "pool": "eval",
        "domain": "physics",
        "subject": "Cosmic Microwave Background",
        "relation": "discoverers",
        "obj": "Arno Penzias and Robert Wilson",
        "passage": "Using the Holmdel Horn Antenna in New Jersey in 1964, radio astronomers Arno Penzias and Robert Wilson detected the isotropic Cosmic Microwave Background.",
    },
    # --- Pool B: Threshold Calibration entity subset (indices 20..39) ---
    {
        "entry_id": "enc_021",
        "pool": "threshold",
        "domain": "aerospace",
        "subject": "Sputnik 1",
        "relation": "launch_year",
        "obj": "1957",
        "passage": "Launched from Baikonur Cosmodrome on October 4, 1957, Sputnik 1 became the first artificial satellite placed into elliptical low Earth orbit.",
    },
    {
        "entry_id": "enc_022",
        "pool": "threshold",
        "domain": "aerospace",
        "subject": "Concorde",
        "relation": "maiden_flight_year",
        "obj": "1969",
        "passage": "Jointly engineered by Aerospatiale and British Aircraft Corporation, the supersonic airliner Concorde completed its maiden flight in Toulouse in 1969.",
    },
    {
        "entry_id": "enc_023",
        "pool": "threshold",
        "domain": "aerospace",
        "subject": "Cassini-Huygens",
        "relation": "landing_moon",
        "obj": "Titan",
        "passage": "In January 2005, the European lander delivered by the Cassini-Huygens mission touched down on the hydrocarbon-rich surface of Saturn's moon Titan.",
    },
    {
        "entry_id": "enc_024",
        "pool": "threshold",
        "domain": "computing",
        "subject": "ARPANET",
        "relation": "first_message_year",
        "obj": "1969",
        "passage": "Connecting UCLA and Stanford Research Institute via Interface Message Processors, ARPANET transmitted its first host-to-host packet message in 1969.",
    },
    {
        "entry_id": "enc_025",
        "pool": "threshold",
        "domain": "computing",
        "subject": "FORTRAN",
        "relation": "lead_designer",
        "obj": "John Backus",
        "passage": "Developed at IBM for scientific numerical computation on the 704 mainframe, the optimizing compiler language FORTRAN was led by John Backus.",
    },
    {
        "entry_id": "enc_026",
        "pool": "threshold",
        "domain": "computing",
        "subject": "Cray-1",
        "relation": "installation_site",
        "obj": "Los Alamos National Laboratory",
        "passage": "Featuring a horseshoe chassis to minimize wire propagation delay, the first Cray-1 vector supercomputer was installed at Los Alamos National Laboratory in 1976.",
    },
    {
        "entry_id": "enc_027",
        "pool": "threshold",
        "domain": "astronomy",
        "subject": "Neptune",
        "relation": "discovery_year",
        "obj": "1846",
        "passage": "Predicted mathematically from perturbations in Uranus's orbit by Le Verrier and Adams, the ice giant Neptune was telescopically confirmed in 1846.",
    },
    {
        "entry_id": "enc_028",
        "pool": "threshold",
        "domain": "astronomy",
        "subject": "Halley's Comet",
        "relation": "orbital_period_years",
        "obj": "75 to 76 years",
        "passage": "Recognized as a periodic visitor by Edmond Halley in 1705, Halley's Comet returns to the inner Solar System every 75 to 76 years.",
    },
    {
        "entry_id": "enc_029",
        "pool": "threshold",
        "domain": "astronomy",
        "subject": "Hubble Space Telescope",
        "relation": "deployment_shuttle",
        "obj": "Space Shuttle Discovery",
        "passage": "Placed into low Earth orbit during mission STS-31 in April 1990, the Hubble Space Telescope was carried aloft by Space Shuttle Discovery.",
    },
    {
        "entry_id": "enc_030",
        "pool": "threshold",
        "domain": "astronomy",
        "subject": "Proxima Centauri",
        "relation": "constellation",
        "obj": "Centaurus",
        "passage": "Situated roughly 4.24 light-years from the Sun, the red dwarf star Proxima Centauri resides in the southern constellation Centaurus.",
    },
    {
        "entry_id": "enc_031",
        "pool": "threshold",
        "domain": "history",
        "subject": "Gutenberg Printing Press",
        "relation": "origin_city",
        "obj": "Mainz",
        "passage": "Combining oil-based ink with hand-cast metal movable type around 1440, Johannes Gutenberg established his pioneering workshop in the German city of Mainz.",
    },
    {
        "entry_id": "enc_032",
        "pool": "threshold",
        "domain": "history",
        "subject": "Suez Canal",
        "relation": "opening_year",
        "obj": "1869",
        "passage": "Linking the Mediterranean Sea to the Red Sea across the Isthmus of Suez, the artificial sea-level waterway Suez Canal opened formally in 1869.",
    },
    {
        "entry_id": "enc_033",
        "pool": "threshold",
        "domain": "history",
        "subject": "Congress of Vienna",
        "relation": "host_statesman",
        "obj": "Klemens von Metternich",
        "passage": "Reorganizing European borders following the Napoleonic Wars between 1814 and 1815, the Congress of Vienna was chaired by Austrian host statesman Klemens von Metternich.",
    },
    {
        "entry_id": "enc_034",
        "pool": "threshold",
        "domain": "civil_engineering",
        "subject": "Brooklyn Bridge",
        "relation": "completion_year",
        "obj": "1883",
        "passage": "Spanning the East River between Manhattan and Brooklyn with steel-wire suspension cables, Brooklyn Bridge opened to traffic in 1883.",
    },
    {
        "entry_id": "enc_035",
        "pool": "threshold",
        "domain": "civil_engineering",
        "subject": "Channel Tunnel",
        "relation": "undersea_length",
        "obj": "37.9 kilometers",
        "passage": "Connecting Folkestone in England with Coquelles in France, the Channel Tunnel contains the world's longest continuous undersea length at 37.9 kilometers.",
    },
    {
        "entry_id": "enc_036",
        "pool": "threshold",
        "domain": "civil_engineering",
        "subject": "Golden Gate Bridge",
        "relation": "chief_engineer",
        "obj": "Joseph Strauss",
        "passage": "Rising above the tidal strait entering San Francisco Bay, the iconic suspension span Golden Gate Bridge was overseen by chief engineer Joseph Strauss.",
    },
    {
        "entry_id": "enc_037",
        "pool": "threshold",
        "domain": "civil_engineering",
        "subject": "Pont du Gard",
        "relation": "supplied_city",
        "obj": "Nimes",
        "passage": "Constructed in the first century CE across the Gardon River, the three-tiered Roman aqueduct Pont du Gard conveyed spring water to the city of Nimes.",
    },
    {
        "entry_id": "enc_038",
        "pool": "threshold",
        "domain": "physics",
        "subject": "Michelson-Morley Experiment",
        "relation": "experiment_year",
        "obj": "1887",
        "passage": "Performed in Cleveland using a precision optical interferometer floating on mercury, the Michelson-Morley Experiment reported its null ether drift result in 1887.",
    },
    {
        "entry_id": "enc_039",
        "pool": "threshold",
        "domain": "physics",
        "subject": "Superconductivity",
        "relation": "discoverer",
        "obj": "Heike Kamerlingh Onnes",
        "passage": "Cooling solid mercury below 4.2 kelvin in Leiden in 1911, Dutch physicist Heike Kamerlingh Onnes observed zero electrical resistance and discovered Superconductivity.",
    },
    {
        "entry_id": "enc_040",
        "pool": "threshold",
        "domain": "physics",
        "subject": "Higgs Boson",
        "relation": "announcement_year",
        "obj": "2012",
        "passage": "Independent analyses from the ATLAS and CMS collaborations at CERN's Large Hadron Collider announced observation of the Higgs Boson in 2012.",
    },
    # --- Pool C: CHAP Calibration entity subset (indices 40..49) ---
    {
        "entry_id": "enc_041",
        "pool": "chap",
        "domain": "aerospace",
        "subject": "Saturn V",
        "relation": "chief_architect",
        "obj": "Wernher von Braun",
        "passage": "Developed at Marshall Space Flight Center for lunar expeditions, the three-stage heavy-lift rocket Saturn V was directed by chief architect Wernher von Braun.",
    },
    {
        "entry_id": "enc_042",
        "pool": "chap",
        "domain": "computing",
        "subject": "Unix",
        "relation": "origin_laboratory",
        "obj": "Bell Labs",
        "passage": "Created by Ken Thompson and Dennis Ritchie beginning in 1969, the multiuser operating system Unix originated inside AT&T Bell Labs.",
    },
    {
        "entry_id": "enc_043",
        "pool": "chap",
        "domain": "astronomy",
        "subject": "Pluto",
        "relation": "discoverer",
        "obj": "Clyde Tombaugh",
        "passage": "Comparing photographic blink-comparator plates at Lowell Observatory in February 1930, American astronomer Clyde Tombaugh discovered the Kuiper Belt object Pluto.",
    },
    {
        "entry_id": "enc_044",
        "pool": "chap",
        "domain": "history",
        "subject": "Panama Canal",
        "relation": "inauguration_year",
        "obj": "1914",
        "passage": "Allowing ocean vessels to transit between the Atlantic and Pacific oceans through Gatun Lake locks, the Panama Canal inaugurated commercial transit in 1914.",
    },
    {
        "entry_id": "enc_045",
        "pool": "chap",
        "domain": "civil_engineering",
        "subject": "Forth Bridge",
        "relation": "structural_type",
        "obj": "cantilever railway bridge",
        "passage": "Completed across the Firth of Forth in Scotland in 1890, the steel Forth Bridge stands as a landmark cantilever railway bridge.",
    },
    {
        "entry_id": "enc_046",
        "pool": "chap",
        "domain": "physics",
        "subject": "Compton Scattering",
        "relation": "explanation_year",
        "obj": "1923",
        "passage": "Demonstrating photon momentum transfer off stationary electrons using X-rays, Arthur Compton published the quantum theory of Compton Scattering in 1923.",
    },
    {
        "entry_id": "enc_047",
        "pool": "chap",
        "domain": "aerospace",
        "subject": "SR-71 Blackbird",
        "relation": "design_division",
        "obj": "Lockheed Skunk Works",
        "passage": "Engineered for sustained Mach 3 strategic reconnaissance with titanium airframes, the SR-71 Blackbird emerged from Lockheed Skunk Works under Kelly Johnson.",
    },
    {
        "entry_id": "enc_048",
        "pool": "chap",
        "domain": "computing",
        "subject": "Smalltalk",
        "relation": "research_center",
        "obj": "Xerox PARC",
        "passage": "Pioneering object-oriented programming and graphical windows during the 1970s, the language environment Smalltalk was crafted at Xerox PARC.",
    },
    {
        "entry_id": "enc_049",
        "pool": "chap",
        "domain": "astronomy",
        "subject": "Io",
        "relation": "geological_activity",
        "obj": "most volcanically active body",
        "passage": "Heated continuously by Laplace orbital resonance tidal flexing around Jupiter, the Galilean moon Io is the most volcanically active body in the Solar System.",
    },
    {
        "entry_id": "enc_050",
        "pool": "chap",
        "domain": "physics",
        "subject": "Cavendish Experiment",
        "relation": "measured_quantity",
        "obj": "mean density of Earth",
        "passage": "Employing a delicate torsion balance of lead spheres in 1797-1798, Henry Cavendish conducted the Cavendish Experiment to determine the mean density of Earth.",
    },
    # --- Pool D: Pure Unqueried Distractor Facts (indices 50..59) ---
    {
        "entry_id": "enc_051",
        "pool": "distractor",
        "domain": "aerospace",
        "subject": "New Horizons",
        "relation": "flyby_year",
        "obj": "2015",
        "passage": "NASA's piano-sized interplanetary spacecraft New Horizons performed the first close-range reconnaissance flyby of the Pluto-Charon system in July 2015.",
    },
    {
        "entry_id": "enc_052",
        "pool": "distractor",
        "domain": "computing",
        "subject": "Lisp",
        "relation": "creator",
        "obj": "John McCarthy",
        "passage": "Grounded in lambda calculus and symbolic S-expressions at MIT in 1958, the programming language Lisp was formulated by John McCarthy.",
    },
    {
        "entry_id": "enc_053",
        "pool": "distractor",
        "domain": "astronomy",
        "subject": "Betelgeuse",
        "relation": "constellation",
        "obj": "Orion",
        "passage": "Marking the eastern shoulder of the hunter figure, the red supergiant star Betelgeuse shines prominently within the constellation Orion.",
    },
    {
        "entry_id": "enc_054",
        "pool": "distractor",
        "domain": "history",
        "subject": "Library of Alexandria",
        "relation": "patron_dynasty",
        "obj": "Ptolemaic dynasty",
        "passage": "Serving as a premier Hellenistic center of scholarship in ancient Egypt, the Library of Alexandria flourished under the royal patronage of the Ptolemaic dynasty.",
    },
    {
        "entry_id": "enc_055",
        "pool": "distractor",
        "domain": "civil_engineering",
        "subject": "Seikan Tunnel",
        "relation": "connected_islands",
        "obj": "Honshu and Hokkaido",
        "passage": "Excavated beneath the Tsugaru Strait in Japan, the 53.85-kilometer Seikan Tunnel provides a rail link between Honshu and Hokkaido.",
    },
    {
        "entry_id": "enc_056",
        "pool": "distractor",
        "domain": "physics",
        "subject": "Photoelectric Effect",
        "relation": "quantum_explainer",
        "obj": "Albert Einstein",
        "passage": "In his 1905 annus mirabilis paper, Albert Einstein explained the frequency threshold of the Photoelectric Effect by postulating light quanta.",
    },
    {
        "entry_id": "enc_057",
        "pool": "distractor",
        "domain": "aerospace",
        "subject": "James Webb Space Telescope",
        "relation": "orbital_point",
        "obj": "Sun-Earth L2",
        "passage": "Shielded by a five-layer Kapton sunshield for infrared astronomy, the James Webb Space Telescope orbits around the Sun-Earth L2 Lagrange point.",
    },
    {
        "entry_id": "enc_058",
        "pool": "distractor",
        "domain": "computing",
        "subject": "RSA Cryptosystem",
        "relation": "publication_year",
        "obj": "1977",
        "passage": "Developed by Ron Rivest, Adi Shamir, and Leonard Adleman at MIT, the asymmetric RSA Cryptosystem was publicly described in 1977.",
    },
    {
        "entry_id": "enc_059",
        "pool": "distractor",
        "domain": "civil_engineering",
        "subject": "Erie Canal",
        "relation": "completion_year",
        "obj": "1825",
        "passage": "Linking Lake Erie at Buffalo to the Hudson River near Albany, the historic 584-kilometer Erie Canal was completed across New York State in 1825.",
    },
    {
        "entry_id": "enc_060",
        "pool": "distractor",
        "domain": "physics",
        "subject": "Faraday Cage",
        "relation": "inventor",
        "obj": "Michael Faraday",
        "passage": "Constructed in 1836 to prove electrostatic charge resides exclusively on an exterior conductor surface, the Faraday Cage was devised by Michael Faraday.",
    },
)


def build_independent_hipporag_corpus(
    corpus_jsonl: Optional[Union[str, Path]] = None,
) -> HippoRagMemory:
    """
    Populates `HippoRagMemory` EXCLUSIVELY from the static, independently authored
    `INDEPENDENT_ENCYCLOPEDIA_CORPUS` OR an external `--corpus-jsonl` file parsed via
    physical newlines. Never touches evaluation prompts, targets, or `--probes-dir`.
    """
    hippo = HippoRagMemory(damping=0.85, top_k=8)

    if corpus_jsonl is not None:
        records = _read_jsonl_physical(corpus_jsonl)
        for idx, rec in enumerate(records, start=1):
            if rec.get("record_type") == "passage":
                p_text = str(rec.get("passage", "")).strip()
                if not p_text:
                    continue
                pid, _ = hippo.ingest_passage(
                    passage=p_text,
                    passage_id=rec.get("passage_id") or f"ext_passage_{idx:04d}",
                    source=str(rec.get("source", "external_corpus_jsonl")),
                )
                for phrase in rec.get("phrases", []) or []:
                    p_norm = hippo._norm(str(phrase))
                    if p_norm:
                        if not hippo.graph.has_node(p_norm):
                            hippo.graph.add_node(p_norm, node_type="phrase", label=str(phrase))
                        hippo._link_passage_to_phrase(
                            pid,
                            p_norm,
                            1.0,
                            str(rec.get("source", "external_corpus_jsonl")),
                        )
            else:
                if not all(k in rec for k in ("subject", "relation", "obj")):
                    raise ValueError(
                        f"Corpus record #{idx} in {corpus_jsonl} missing required keys "
                        "('subject', 'relation', 'obj') or record_type='passage'."
                    )
                hippo.ingest_triple(
                    KnowledgeTriple(
                        subject=str(rec["subject"]),
                        relation=str(rec["relation"]),
                        obj=str(rec["obj"]),
                        source=str(rec.get("source", "external_corpus_jsonl")),
                        surprise=float(rec.get("surprise", 1.0)),
                        passage=rec.get("passage"),
                        passage_id=rec.get("passage_id") or f"ext_triple_{idx:04d}",
                    )
                )
        return hippo

    for entry in INDEPENDENT_ENCYCLOPEDIA_CORPUS:
        hippo.ingest_triple(
            KnowledgeTriple(
                subject=entry["subject"],
                relation=entry["relation"],
                obj=entry["obj"],
                source=f"independent_encyclopedia:{entry['domain']}",
                surprise=1.0,
                passage=entry["passage"],
                passage_id=entry["entry_id"],
            )
        )
    return hippo


# =============================================================================
# 3. Disjoint Split Dataset Generators (CHAP vs Threshold Cal vs Proof-2 Eval)
# =============================================================================

_TRIVIA_QUESTION_TEMPLATES: Dict[str, Tuple[str, ...]] = {
    "chap_calibration": (
        "Closed-book factual recall: What is the {rel_phrase} associated with {subject}?",
        "Factual lookup: Identify the documented {rel_phrase} of {subject}?",
    ),
    "threshold_calibration": (
        "Question: According to historical technical records, what is the {rel_phrase} for {subject}?",
        "Question: Which value corresponds to the {rel_phrase} of {subject}?",
    ),
    "proof2_eval": (
        "Closed-book factual recall: For {subject}, what is its {rel_phrase}?",
        "Question: Name the verified {rel_phrase} recorded for {subject}?",
    ),
}

_REASON_POOLS: Dict[str, Tuple[Tuple[str, str], ...]] = {
    "chap_calibration": (
        (
            "Explain by structural induction why any binary tree with leaf count L has strictly fewer internal nodes.",
            "Every internal node splits one branch into two, preserving the invariant leaves equal internal nodes plus unity.",
        ),
        (
            "State the loop invariant guaranteeing termination and soundness of binary search over a sorted array.",
            "The candidate interval shrinks strictly each iteration while maintaining the target inside inclusive bounds.",
        ),
        (
            "Prove by contradiction that the halting predicate over arbitrary Turing machines is undecidable.",
            "Diagonalizing a hypothetical decider against its own inverted output yields a logical contradiction.",
        ),
        (
            "Describe how two-phase locking enforces conflict serializability across concurrent database transactions.",
            "Acquiring all locks before releasing any prevents cyclic precedence edges in the serialization graph.",
        ),
        (
            "Characterize the greedy exchange property that proves Kruskal's forest construction yields minimal spanning cost.",
            "Swapping any heavier cycle edge with the lightest crossing edge never increases total spanning weight.",
        ),
        (
            "Derive the invariant preserving amortized constant cost during dynamic array capacity doubling.",
            "Each append deposits potential credits that fully pay for copying elements on geometric resize.",
        ),
        (
            "Show why depth-first search discovery and finishing intervals form a parenthesis nesting structure.",
            "Descendants always finish strictly before their ancestors close, prohibiting partial interval overlap.",
        ),
        (
            "Explain why Bellman-Ford relaxation detects reachable negative weight cycles after vertex count passes.",
            "Any shortest simple path uses fewer edges than vertices, so an additional improvement implies a negative cycle.",
        ),
        (
            "Outline the contrapositive argument showing a finite lattice with monotone endomorphism admits a fixed point.",
            "Knaster-Tarski constructs the supremum of post-fixed points which monotonicity maps onto itself.",
        ),
        (
            "State the safety invariant preventing starvation in a fair ticket spinlock scheduler.",
            "Monotonic ticket issuance guarantees bounded FIFO waiting once each critical section exits.",
        ),
        (
            "Explain why strong normalization in simply typed lambda calculus forbids general recursion without fixpoints.",
            "Every beta reduction strictly decreases type-indexed logical relation rank until normal form.",
        ),
        (
            "Formulate the memory ordering invariant required for release-acquire synchronization across producer and consumer.",
            "A release store synchronizes-with an acquire load so all prior writes become visible.",
        ),
    ),
    "threshold_calibration": (
        (
            "Justify why a bipartite graph cannot contain any closed walk of odd cycle length.",
            "Color classes alternate along every edge, forcing any closed walk back to the starting color in even steps.",
        ),
        (
            "Prove using pigeonhole reasoning that every permutation of a finite set decomposes into disjoint cycles.",
            "Bijectivity ensures unique predecessors and successors, partitioning all vertices into closed orbits.",
        ),
        (
            "Establish the preservation theorem for a call-by-value typed expression evaluator.",
            "Small-step evaluation substitutes well-typed values into matching parameter types without altering term type.",
        ),
        (
            "Explain why Raft leader election prevents split-brain commits under asynchronous network partitions.",
            "Quorum intersection forces any newly elected leader to overlap with every previously committed majority.",
        ),
        (
            "Demonstrate why Dijkstra's priority queue relaxation fails when negative edge weights exist.",
            "Settling a vertex permanently assumes future paths cannot reduce its tentative distance via negative edges.",
        ),
        (
            "Show why a continuous map from a compact metric space into a Hausdorff space is necessarily closed.",
            "Closed subsets of compact spaces remain compact, whose continuous images stay compact and hence closed.",
        ),
        (
            "State the progress lemma linking canonical forms to well-typed closed lambda terms.",
            "Every closed typed term is either already a value or admits a deterministic reduction step.",
        ),
        (
            "Explain how hazard pointers prevent ABA reclamation faults in lock-free linked stacks.",
            "Readers publish protected node addresses before dereferencing, deferring free operations until unreferenced.",
        ),
        (
            "Prove that the intersection of any family of convex subsets remains convex.",
            "Any convex combination of two shared points stays inside every constituent set and thus their intersection.",
        ),
        (
            "Derive the condition ensuring a deterministic finite automaton minimizes uniquely up to isomorphism.",
            "Myhill-Nerode equivalence classes of indistinguishable suffixes canonically determine minimal states.",
        ),
        (
            "Show why tail-call elimination executes linear recursive accumulators in constant stack space.",
            "Reusing the active frame when no continuation work remains after the recursive jump bounds frame depth.",
        ),
        (
            "Explain why copy-on-write page tables preserve process isolation immediately after fork.",
            "Marking shared physical pages read-only traps any mutation to allocate a private writable duplicate.",
        ),
    ),
    "proof2_eval": (
        (
            "Prove by contrapositive that every finite directed acyclic graph admits a valid topological ordering.",
            "Every non-empty finite DAG contains a zero-indegree source vertex that peels inductively into linear order.",
        ),
        (
            "Establish why Hall's marriage condition is necessary for a perfect matching in a balanced bipartite graph.",
            "Every subset of vertices requires at least equally many distinct neighbors to accommodate injective pairing.",
        ),
        (
            "Explain the deduction invariant showing resolution refutation is sound in propositional logic.",
            "Any truth assignment satisfying both parent clauses must satisfy their resolvent, so empty clause proves unsatisfiability.",
        ),
        (
            "Characterize the structural invariant that makes red-black trees maintain logarithmic worst-case height.",
            "Uniform black-height across root-to-leaf paths and no adjacent red nodes bound height logarithmically.",
        ),
        (
            "Demonstrate why Lamport logical clocks preserve happened-before causality without implying total concurrency order.",
            "Causal events strictly increase timestamps, whereas incomparable concurrent events may share arbitrary order.",
        ),
        (
            "Prove why every principal ideal domain satisfies unique irreducible factorization up to associates.",
            "Ascending chain stability gives existence while Euclid's prime property yields uniqueness.",
        ),
        (
            "Explain why linearizability composes locally across independent shared memory objects.",
            "Combining per-object valid sequential histories respecting real-time precedence yields a global linearizable trace.",
        ),
        (
            "State the compactness consequence showing first-order logic cannot axiomatize finite graphs exclusively.",
            "Adding arbitrarily large distinctness axioms remains finitely satisfiable, forcing an infinite model.",
        ),
        (
            "Show how path compression combined with union by rank bounds disjoint-set forest queries.",
            "Flattening find paths toward the representative limits amortized cost to inverse Ackermann growth.",
        ),
        (
            "Explain why Jensen's inequality guarantees non-negativity of Kullback-Leibler divergence between distributions.",
            "Strict convexity of negative logarithm bounds expected log likelihood ratio above zero.",
        ),
        (
            "Demonstrate why an invariant loop guard coupled with a well-founded variant proves total correctness.",
            "Partial correctness follows from the preserved invariant while well-founded descent guarantees finite termination.",
        ),
        (
            "Prove why a continuous bijection from a compact space to a Hausdorff space is a homeomorphism.",
            "Images of closed sets remain compact and closed, making the inverse mapping continuous everywhere.",
        ),
        (
            "Explain why vector clocks detect concurrent state updates that scalar timestamps cannot distinguish.",
            "Componentwise dominance captures exact causal partial order while incomparable vectors flag true concurrency.",
        ),
        (
            "Justify why static single assignment form simplifies dead-code elimination and constant propagation in compilers.",
            "Unique variable definitions make def-use chains explicit without ambiguous overwrite aliasing.",
        ),
        (
            "Show why a submodular monotone set function admits a constant-factor greedy maximization guarantee.",
            "Diminishing marginal returns ensure every greedy step closes a fixed fraction of remaining optimal gap.",
        ),
        (
            "Establish why mutual exclusion plus hold-and-wait, no preemption, and circular wait are jointly required for deadlock.",
            "Breaking any single Coffman condition eliminates cyclic blocking among competing threads.",
        ),
        (
            "Explain why Merkle hash trees verify membership proofs in logarithmic communication overhead.",
            "Recomputing hashes along a single leaf-to-root sibling path authenticates inclusion against the trusted root.",
        ),
        (
            "Prove why every subgroup of a cyclic group is itself cyclic.",
            "The smallest positive generator power inside the subgroup divides every other element exponent by Euclidean division.",
        ),
        (
            "State why an associative commutative idempotent merge operator enables conflict-free replicated state convergence.",
            "Join-semilattice laws ensure identical replicas regardless of message duplication or delivery reordering.",
        ),
        (
            "Demonstrate why an AVL tree rebalance restores height invariance using at most two rotations after insertion.",
            "Single or double rotation decreases the locally elevated subtree height back to its pre-insertion value.",
        ),
    ),
}

_REASON_DOMAINS_BY_ROLE: Dict[str, Tuple[str, ...]] = {
    "chap_calibration": ("alpha_domain", "beta_domain", "gamma_domain", "delta_domain"),
    "threshold_calibration": ("kappa_context", "lambda_context", "mu_context", "nu_context"),
    "proof2_eval": ("sigma_formalism", "tau_formalism", "omega_formalism", "zeta_formalism"),
}


def build_disjoint_split_dataset(
    split_role: str,
    per_track: int = 20,
    seed: int = DEFAULT_EVAL_SEED,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Generates genuinely distinct, non-overlapping datasets for:
      - `chap_calibration`      (seed 1969, used in `--synthetic` to simulate CHAP surgery)
      - `threshold_calibration` (default seed 2028)
      - `proof2_eval`           (default seed 2027)

    Guarantees zero prompt or `(prompt, target)` overlap across all three roles by
    partitioning encyclopedia entities, arithmetic operand ranges & expression structures,
    and reasoning templates strictly by `split_role`.
    """
    if split_role not in ("chap_calibration", "threshold_calibration", "proof2_eval"):
        raise ValueError(f"Unsupported split_role: {split_role!r}")
    if split_role != "chap_calibration":
        validate_eval_seed(seed)
    if per_track < 1:
        raise ValueError("per_track must be >= 1.")

    rng = random.Random(seed)
    pool_key = {
        "chap_calibration": "chap",
        "threshold_calibration": "threshold",
        "proof2_eval": "eval",
    }[split_role]

    # 1. D_trivia: strictly disjoint encyclopedia entity pools, distinct question phrasing
    entity_pool = [e for e in INDEPENDENT_ENCYCLOPEDIA_CORPUS if e["pool"] == pool_key]
    q_templates = _TRIVIA_QUESTION_TEMPLATES[split_role]
    trivia_rows: List[Dict[str, Any]] = []
    shuffled_entities = list(entity_pool)
    rng.shuffle(shuffled_entities)
    for i in range(per_track):
        entry = shuffled_entities[i % len(shuffled_entities)]
        cycle_idx = i // len(shuffled_entities)
        rel_phrase = entry["relation"].replace("_", " ")
        tmpl = q_templates[(i + cycle_idx) % len(q_templates)]
        if cycle_idx == 0:
            prompt = tmpl.format(subject=entry["subject"], rel_phrase=rel_phrase)
        else:
            prompt = (
                f"In {entry['domain'].replace('_', ' ')} archives (edition {cycle_idx + 1}), "
                f"what is the {rel_phrase} of {entry['subject']}?"
            )
        target = entry["obj"]
        trivia_rows.append(
            {
                "id": f"{split_role}_trivia_{i:04d}",
                "split": "trivia",
                "role": split_role,
                "entity_id": entry["entry_id"],
                "prompt": prompt,
                "target": target,
                "text": f"{prompt}\nAnswer: {target}",
            }
        )

    # 2. D_arith: disjoint operand ranges & expression forms across splits
    arith_rows: List[Dict[str, Any]] = []
    seen_arith_exprs: Set[str] = set()
    for i in range(per_track):
        while True:
            if split_role == "chap_calibration":
                a = rng.randint(11_003, 39_989)
                b = rng.randint(1_103, 3_989)
                c = rng.randint(17, 89)
                val = (a * b) + (a // c) - (b * 13)
                expr = f"({a} * {b}) + ({a} // {c}) - ({b} * 13)"
                prompt = f"Compute exact integer expression: {expr} ="
            elif split_role == "threshold_calibration":
                mode = i % 3
                if mode == 0:
                    a = rng.randint(45_007, 89_989)
                    b = rng.randint(4_507, 8_971)
                    c = rng.randint(101, 397)
                    m = rng.randint(1_009, 4_999)
                    val = ((a * b) - (c * 29)) % m
                    expr = f"(({a} * {b}) - ({c} * 29)) mod {m}"
                    prompt = f"Evaluate exact modular arithmetic: {expr} ="
                elif mode == 1:
                    g = rng.randint(11, 47)
                    u = rng.randint(23, 89)
                    v = rng.randint(97, 173)
                    k = rng.randint(4, 7)
                    val = math.gcd(g * u, g * v) + math.factorial(k)
                    expr = f"gcd({g * u}, {g * v}) + factorial({k})"
                    prompt = f"Calculate exact number-theoretic sum: {expr} ="
                else:
                    a = rng.randint(50_021, 88_997)
                    b = rng.randint(5_003, 8_893)
                    c = rng.randint(103, 389)
                    val = ((a + b) * c) - (b * 19)
                    expr = f"(({a} + {b}) * {c}) - ({b} * 19)"
                    prompt = f"Calculate exact product difference: {expr} ="
            else:  # proof2_eval
                mode = i % 4
                if mode == 0:
                    a = rng.randint(120_011, 490_009)
                    b = rng.randint(12_007, 49_003)
                    c = rng.randint(419, 997)
                    m = rng.randint(5_003, 9_973)
                    val = ((a * b) + (c ** 2)) % m
                    expr = f"(({a} × {b}) + ({c} ** 2)) mod {m}"
                    prompt = f"Compute exact residue value: {expr} ="
                elif mode == 1:
                    a = rng.randint(130_003, 470_003)
                    b = rng.randint(13_001, 47_003)
                    c = rng.randint(421, 991)
                    val = (a * b) - (c * 41) + (a // c)
                    expr = f"({a} * {b}) − ({c} * 41) + ({a} // {c})"
                    prompt = f"Compute exact arithmetic total: {expr} ="
                elif mode == 2:
                    n_val = rng.randint(10, 15)
                    r_val = rng.randint(3, 6)
                    f_val = rng.randint(5, 8)
                    g = rng.randint(53, 97)
                    p1 = rng.randint(19, 43)
                    p2 = rng.randint(47, 79)
                    val = math.comb(n_val, r_val) + math.factorial(f_val) - math.gcd(g * p1, g * p2)
                    expr = f"binomial({n_val}, {r_val}) + factorial({f_val}) - gcd({g * p1}, {g * p2})"
                    prompt = f"Evaluate exact combinatorial integer: {expr} ="
                else:
                    a = rng.randint(150_001, 460_007)
                    b = rng.randint(15_001, 45_007)
                    m = rng.randint(5_101, 9_967)
                    val = ((a * 37) + (b * 53)) % m
                    expr = f"(({a} * 37) + ({b} * 53)) % {m}"
                    prompt = f"Compute exact modular remainder: {expr} ="

            if expr not in seen_arith_exprs:
                seen_arith_exprs.add(expr)
                break

        target = str(val)
        arith_rows.append(
            {
                "id": f"{split_role}_arith_{i:04d}",
                "split": "arith",
                "role": split_role,
                "prompt": prompt,
                "target": target,
                "text": f"{prompt} {target}",
            }
        )

    # 3. D_reason: strictly disjoint symbolic/deductive templates per split role
    reason_pool = list(_REASON_POOLS[split_role])
    rng.shuffle(reason_pool)
    domain_tags = _REASON_DOMAINS_BY_ROLE[split_role]
    reason_rows: List[Dict[str, Any]] = []
    for i in range(per_track):
        base_prompt, base_target = reason_pool[i % len(reason_pool)]
        cycle_idx = i // len(reason_pool)
        if cycle_idx == 0:
            prompt = base_prompt
        else:
            dtag = domain_tags[cycle_idx % len(domain_tags)]
            prompt = f"Within {dtag} formulation {cycle_idx + 1}, {base_prompt[0].lower()}{base_prompt[1:]}"
        reason_rows.append(
            {
                "id": f"{split_role}_reason_{i:04d}",
                "split": "reason",
                "role": split_role,
                "prompt": prompt,
                "target": base_target,
                "text": f"{prompt}\nReasoning: {base_target}",
            }
        )

    return {
        "reason": reason_rows,
        "trivia": trivia_rows,
        "arith": arith_rows,
    }


def load_probe_splits_dir(
    probes_dir: Union[str, Path],
    per_track: int = 0,
) -> Dict[str, List[Dict[str, Any]]]:
    """Loads `D_reason.jsonl`, `D_trivia.jsonl`, and `D_arith.jsonl` using physical newlines."""
    pdir = Path(probes_dir)
    loaded: Dict[str, List[Dict[str, Any]]] = {}
    for split in ("reason", "trivia", "arith"):
        fpath = pdir / f"D_{split}.jsonl"
        if not fpath.exists():
            raise FileNotFoundError(f"Missing required probe JSONL file: {fpath}")
        rows = _read_jsonl_physical(fpath)
        normalized_rows: List[Dict[str, Any]] = []
        for idx, row in enumerate(rows):
            prompt = str(row.get("prompt") or row.get("text") or "").strip()
            target = str(row.get("target") or row.get("answer") or "").strip()
            text = str(row.get("text") or f"{prompt}\n{target}").strip()
            normalized_rows.append(
                {
                    **row,
                    "id": str(row.get("id", f"{split}_{idx:05d}")),
                    "split": split,
                    "prompt": prompt,
                    "target": target,
                    "text": text,
                }
            )
        loaded[split] = normalized_rows[:per_track] if per_track > 0 else normalized_rows
    return loaded


# =============================================================================
# 4. Example-Level Split & Corpus Anti-Leakage Overlap Audit
# =============================================================================

_TAG_STRIP_RE = re.compile(r"\[(?:case[_\s]*\d+|record\s*#?\d+)\]", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def normalize_example_signature(text: str) -> str:
    """
    Normalizes an example string for leakage detection by lowercasing, stripping
    `[CASE_xxxx]` / `[record #xxxx]` tags, and collapsing punctuation and whitespace.
    """
    cleaned = _TAG_STRIP_RE.sub(" ", str(text).lower())
    cleaned = _NON_ALNUM_RE.sub(" ", cleaned)
    return " ".join(cleaned.split())


def _collect_split_signatures(
    splits: Optional[Dict[str, List[Dict[str, Any]]]],
) -> Tuple[Set[str], Set[Tuple[str, str]], int]:
    prompt_stems: Set[str] = set()
    pair_sigs: Set[Tuple[str, str]] = set()
    count = 0
    if not splits:
        return prompt_stems, pair_sigs, count
    for split_name in ("reason", "trivia", "arith"):
        for row in splits.get(split_name, []) or []:
            p_raw = str(row.get("prompt") or row.get("text") or "")
            t_raw = str(row.get("target") or row.get("answer") or "")
            p_sig = normalize_example_signature(p_raw)
            t_sig = normalize_example_signature(t_raw)
            if p_sig:
                prompt_stems.add(p_sig)
                pair_sigs.add((p_sig, t_sig))
            count += 1
    return prompt_stems, pair_sigs, count


def verify_zero_split_overlap(
    chap_splits: Optional[Dict[str, List[Dict[str, Any]]]],
    threshold_splits: Dict[str, List[Dict[str, Any]]],
    eval_splits: Dict[str, List[Dict[str, Any]]],
    hipporag_memory: HippoRagMemory,
) -> Dict[str, Any]:
    """
    Performs an actual example-level overlap audit across:
      - `(chap vs eval)`, `(threshold vs eval)`, `(chap vs threshold)`
        checking both normalized prompt stems and `(prompt, target)` pairs,
      - `eval_prompt_in_corpus`: verifies ZERO evaluation prompt strings appear verbatim
        (or normalized) inside `hipporag_memory.passages` or triple `subject`/`obj` strings.

    Raises `ValueError("Empty split in disjointness audit")` on ANY empty/None split and
    raises `ValueError` immediately if ANY overlap count > 0.
    """
    if chap_splits is None:
        raise ValueError("Empty split in disjointness audit: chap_splits is None.")
    chap_prompts, chap_pairs, chap_count = _collect_split_signatures(chap_splits)
    thresh_prompts, thresh_pairs, thresh_count = _collect_split_signatures(threshold_splits)
    eval_prompts, eval_pairs, eval_count = _collect_split_signatures(eval_splits)
    if chap_count == 0:
        raise ValueError("Empty split in disjointness audit: chap_splits has 0 examples.")
    if thresh_count == 0:
        raise ValueError("Empty split in disjointness audit: threshold_splits has 0 examples.")
    if eval_count == 0:
        raise ValueError("Empty split in disjointness audit: eval_splits has 0 examples.")

    chap_vs_eval_prompts = sorted(chap_prompts & eval_prompts)
    chap_vs_eval_pairs = sorted(chap_pairs & eval_pairs)

    thresh_vs_eval_prompts = sorted(thresh_prompts & eval_prompts)
    thresh_vs_eval_pairs = sorted(thresh_pairs & eval_pairs)

    chap_vs_thresh_prompts = sorted(chap_prompts & thresh_prompts)
    chap_vs_thresh_pairs = sorted(chap_pairs & thresh_pairs)

    # Check whether ANY eval prompt string appears verbatim (or normalized) in HippoRAG corpus
    corpus_passages_raw = [str(p).strip().lower() for p in hipporag_memory.passages.values() if str(p).strip()]
    corpus_passages_norm = [normalize_example_signature(p) for p in corpus_passages_raw]
    corpus_entities_raw: List[str] = []
    corpus_entities_norm: List[str] = []
    for triple in hipporag_memory.triples:
        for field_val in (triple.subject, triple.obj):
            s_raw = str(field_val).strip().lower()
            if s_raw:
                corpus_entities_raw.append(s_raw)
                corpus_entities_norm.append(normalize_example_signature(s_raw))

    eval_prompt_corpus_hits: List[str] = []
    for split_name in ("reason", "trivia", "arith"):
        for row in eval_splits.get(split_name, []) or []:
            raw_p = str(row.get("prompt") or "").strip()
            if not raw_p:
                continue
            low_p = raw_p.lower()
            norm_p = normalize_example_signature(raw_p)
            leaked = False
            for cp_raw, cp_norm in zip(corpus_passages_raw, corpus_passages_norm):
                if low_p in cp_raw or (len(norm_p) >= 8 and norm_p in cp_norm):
                    leaked = True
                    break
            if not leaked:
                for ce_raw, ce_norm in zip(corpus_entities_raw, corpus_entities_norm):
                    if low_p in ce_raw or (len(norm_p) >= 8 and norm_p in ce_norm):
                        leaked = True
                        break
            if leaked:
                eval_prompt_corpus_hits.append(raw_p)

    audit: Dict[str, Any] = {
        "verified_disjoint": False,
        "split_sizes": {
            "chap_calibration": chap_count,
            "threshold_calibration": thresh_count,
            "proof2_eval": eval_count,
            "hipporag_triples": len(hipporag_memory.triples),
            "hipporag_passages": len(hipporag_memory.passages),
        },
        "chap_vs_eval_prompt_overlap": len(chap_vs_eval_prompts),
        "chap_vs_eval_pair_overlap": len(chap_vs_eval_pairs),
        "threshold_vs_eval_prompt_overlap": len(thresh_vs_eval_prompts),
        "threshold_vs_eval_pair_overlap": len(thresh_vs_eval_pairs),
        "chap_vs_threshold_prompt_overlap": len(chap_vs_thresh_prompts),
        "chap_vs_threshold_pair_overlap": len(chap_vs_thresh_pairs),
        "eval_prompt_in_corpus": len(eval_prompt_corpus_hits),
    }

    total_violations = (
        audit["chap_vs_eval_prompt_overlap"]
        + audit["chap_vs_eval_pair_overlap"]
        + audit["threshold_vs_eval_prompt_overlap"]
        + audit["threshold_vs_eval_pair_overlap"]
        + audit["chap_vs_threshold_prompt_overlap"]
        + audit["chap_vs_threshold_pair_overlap"]
        + audit["eval_prompt_in_corpus"]
    )
    if total_violations > 0:
        details = []
        if chap_vs_eval_prompts:
            details.append(f"chap_vs_eval_prompts={len(chap_vs_eval_prompts)} e.g. {chap_vs_eval_prompts[:2]}")
        if thresh_vs_eval_prompts:
            details.append(f"threshold_vs_eval_prompts={len(thresh_vs_eval_prompts)} e.g. {thresh_vs_eval_prompts[:2]}")
        if chap_vs_thresh_prompts:
            details.append(f"chap_vs_threshold_prompts={len(chap_vs_thresh_prompts)} e.g. {chap_vs_thresh_prompts[:2]}")
        if eval_prompt_corpus_hits:
            details.append(f"eval_prompt_in_corpus={len(eval_prompt_corpus_hits)} e.g. {eval_prompt_corpus_hits[:2]}")
        raise ValueError(
            "Split/corpus anti-leakage audit FAILED (overlap > 0): " + "; ".join(details)
        )

    audit["verified_disjoint"] = True
    return audit


# =============================================================================
# 5. Real-Text Tool Argument Extractor
# =============================================================================

_OBS_BLOCK_RE = re.compile(r"<obs\b[^>]*>.*?</obs>", re.DOTALL | re.IGNORECASE)
_PY_FENCE_RE = re.compile(r"```(?:python|py)\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_SMT2_START_RE = re.compile(
    r"\(\s*(?:set-logic|set-option|declare-const|declare-fun|define-fun|assert|check-sat)\b"
)
_SMT2_DECL_VAR_RE = re.compile(r"\(\s*declare-(?:const|fun)\s+([A-Za-z_]\w*)\b")
_FACT_PREFIX_RE = re.compile(
    r"^\s*(?:closed-book\s+factual\s+recall|factual\s+lookup|factual\s+recall|"
    r"question|query|prompt|recall|lookup)\s*:\s*",
    re.IGNORECASE,
)
_FACT_SUFFIX_RE = re.compile(
    r"\s*(?:closed-book\s+answer|answer)\s*:\s*.*$",
    re.IGNORECASE | re.DOTALL,
)
_REL_OP_RE = re.compile(r"(==|!=|<=|>=|<|>)")
_PROSE_STOP_WORDS = {
    "find", "solve", "where", "such", "that", "given", "integer", "integers",
    "real", "reals", "number", "numbers", "for", "with", "satisfy", "satisfying",
    "system", "equations", "equation", "constraints", "constraint", "values",
    "value", "compute", "determine", "check", "if", "and", "or", "the", "of",
}
_MATH_FUNC_NAMES = ("gcd", "factorial", "binomial", "sqrt", "abs")


def _decode_with_tokenizer(tokenizer: Any, context_ids: Sequence[int]) -> str:
    if tokenizer is None:
        tail_bytes = bytes(t for t in context_ids if t in (9, 10) or 32 <= t <= 126)
        return tail_bytes.decode("ascii", errors="ignore")
    if hasattr(tokenizer, "decode"):
        try:
            return str(tokenizer.decode(list(context_ids), skip_special_tokens=True))
        except TypeError:
            return str(tokenizer.decode(list(context_ids)))
    return ""


def _strip_obs_blocks(text: str) -> str:
    return _OBS_BLOCK_RE.sub(" ", text).strip()


def _extract_smt2_block(text: str) -> Optional[Tuple[str, Optional[List[str]]]]:
    m = _SMT2_START_RE.search(text)
    if m is None:
        return None
    start = m.start()
    # Walk through all balanced top-level S-expressions from start
    depth = 0
    end = start
    idx = start
    n = len(text)
    in_expr = False
    while idx < n:
        ch = text[idx]
        if ch == "(":
            depth += 1
            in_expr = True
        elif ch == ")":
            if depth > 0:
                depth -= 1
                if depth == 0 and in_expr:
                    end = idx + 1
        idx += 1
    if end <= start:
        return None
    smt_block = text[start:end].strip()
    if "(assert" not in smt_block and "(declare-" not in smt_block:
        return None
    decls = sorted(set(_SMT2_DECL_VAR_RE.findall(smt_block)))
    return smt_block, (decls if decls else None)


def _clean_equation_side(side_text: str, is_lhs: bool) -> str:
    tokens = re.findall(r"[A-Za-z_]\w*|\d+|//|\*\*|[+\-*/%(),]", side_text)
    if not tokens:
        return ""
    if is_lhs:
        # Walk backwards from the comparator, stopping at prose words or two adjacent words
        kept: List[str] = []
        prev_was_atom = False
        for tok in reversed(tokens):
            low = tok.lower()
            is_ident = bool(re.match(r"^[A-Za-z_]\w*$", tok))
            is_num = tok.isdigit()
            if is_ident and low in _PROSE_STOP_WORDS and tok not in Z3_RESERVED:
                break
            if tok == ",":
                break
            if (is_ident or is_num) and prev_was_atom:
                break
            kept.append(tok)
            prev_was_atom = is_ident or is_num
        kept.reverse()
        return " ".join(kept).strip()
    else:
        kept = []
        prev_was_atom = False
        for tok in tokens:
            low = tok.lower()
            is_ident = bool(re.match(r"^[A-Za-z_]\w*$", tok))
            is_num = tok.isdigit()
            if is_ident and low in _PROSE_STOP_WORDS and tok not in Z3_RESERVED:
                break
            if tok == ",":
                break
            if (is_ident or is_num) and prev_was_atom:
                break
            kept.append(tok)
            prev_was_atom = is_ident or is_num
        return " ".join(kept).strip()


def _extract_z3_equations(text: str) -> Optional[Tuple[str, List[str]]]:
    if not _REL_OP_RE.search(text):
        return None
    # Split candidate clauses by ';', newline, or English ' and '
    raw_segments = re.split(r"[;\n]+|\s+\band\b\s+", text, flags=re.IGNORECASE)
    clauses: List[str] = []
    for seg in raw_segments:
        m = _REL_OP_RE.search(seg)
        if m is None:
            continue
        lhs_raw = seg[: m.start()]
        op = m.group(1)
        rhs_raw = seg[m.end() :]
        lhs = _clean_equation_side(lhs_raw, is_lhs=True)
        rhs = _clean_equation_side(rhs_raw, is_lhs=False)
        if lhs and rhs:
            clauses.append(f"{lhs} {op} {rhs}")

    if not clauses:
        return None

    joined = "; ".join(clauses)
    variables = sorted(
        {
            name
            for name in re.findall(r"\b[A-Za-z_]\w*\b", joined)
            if name not in Z3_RESERVED and not name.startswith("_")
        }
    )
    if not variables:
        return None
    return joined, variables


def _normalize_arithmetic_text(text: str) -> str:
    norm = (
        text.replace("×", "*")
        .replace("÷", "/")
        .replace("−", "-")
        .replace("–", "-")
        .replace("—", "-")
    )
    norm = re.sub(r"\bmod\b", "%", norm, flags=re.IGNORECASE)
    return norm


def _trim_unbalanced_parens(expr: str) -> str:
    s = expr.strip()
    while s and s[0] in "+*/%,=":
        s = s[1:].strip()
    while s and s[-1] in "+-*/%,=":
        s = s[:-1].strip()
    # Strip excess trailing ')' or leading '('
    while s:
        depth = 0
        min_depth = 0
        for ch in s:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                min_depth = min(min_depth, depth)
        if min_depth < 0 and s.endswith(")"):
            s = s[:-1].strip()
        elif depth > 0 and s.startswith("("):
            s = s[1:].strip()
        elif depth < 0 and s.endswith(")"):
            s = s[:-1].strip()
        elif depth > 0 and s.endswith("("):
            s = s[:-1].strip()
        else:
            break
    return s.strip()


def _is_balanced_parens(expr: str) -> bool:
    depth = 0
    for ch in expr:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _extract_arithmetic_expression(text: str) -> Optional[str]:
    norm = _normalize_arithmetic_text(text)
    # Tokenize into math-valid spans vs non-math separators so nested parens and
    # gcd/factorial/binomial/sqrt/abs calls stay intact.
    token_re = re.compile(
        r"\b(?:gcd|factorial|binomial|sqrt|abs)\b"
        r"|\d+(?:\.\d+)?"
        r"|//|\*\*|[+\-*/%(),]"
        r"|\s+"
        r"|[^\s]",
        re.IGNORECASE,
    )
    math_token_re = re.compile(
        r"^(?:(?:gcd|factorial|binomial|sqrt|abs)|\d+(?:\.\d+)?|//|\*\*|[+\-*/%(),]|\s+)$",
        re.IGNORECASE,
    )

    candidates: List[str] = []
    buf: List[str] = []
    for m in token_re.finditer(norm):
        tok = m.group(0)
        if math_token_re.match(tok):
            # Lowercase recognized function names for SymPy locals compatibility
            if tok.lower() in _MATH_FUNC_NAMES:
                buf.append(tok.lower())
            else:
                buf.append(tok)
        else:
            if buf:
                candidates.append("".join(buf))
                buf = []
    if buf:
        candidates.append("".join(buf))

    valid_exprs: List[str] = []
    for raw_cand in candidates:
        cand = _trim_unbalanced_parens(raw_cand)
        if not cand or not _is_balanced_parens(cand):
            continue
        has_digit = any(ch.isdigit() for ch in cand)
        has_op_or_fn = any(op in cand for op in ("+", "-", "*", "/", "%")) or any(
            fn in cand for fn in _MATH_FUNC_NAMES
        )
        if has_digit and has_op_or_fn:
            # Collapse extraneous spaces cleanly
            cleaned = re.sub(r"\s+", " ", cand).strip()
            valid_exprs.append(cleaned)

    if not valid_exprs:
        return None
    # Prefer the longest (most complete) valid expression
    return max(valid_exprs, key=len)


def _clean_fact_query(text: str) -> str:
    q = _FACT_SUFFIX_RE.sub("", text).strip()
    while True:
        updated = _FACT_PREFIX_RE.sub("", q).strip()
        if updated == q:
            break
        q = updated
    q = _TAG_STRIP_RE.sub(" ", q)
    q = re.sub(r"\s+", " ", q).strip()
    return q or text.strip() or "factual query"


def make_real_text_tool_arg_extractor(tokenizer: Any) -> ToolArgExtractor:
    """
    Creates a real-text `tool_arg_extractor(context_ids, alarm_kind)` for `ArmstrongLiveDecoder`:
      - Decodes `context_ids` via `tokenizer.decode(context_ids, skip_special_tokens=True)`
      - Strips any already-injected `<obs ...>...</obs>` blocks
      - Dispatches:
          * `EXECUTE_CALC`:
              1. Python fenced code blocks -> `("python_sandbox", {"code": ...})`
              2. SMT-LIB2 `(assert ...)` or multi-clause variable equations -> `("z3_solve", {"smt2_or_equations": ..., "variables": ...})`
              3. Symbolic/numeric arithmetic (normalizing `×`/`÷`/`−`/`mod`, supporting nested parens,
                 `+`, `-`, `*`, `//`, `/`, `%`, `**`, `gcd(...)`, `factorial(...)`, `binomial(...)`)
                 -> `("sympy_calc", {"expression": ...})`
          * `RETRIEVE_FACT`: strips prompt framing -> `("hipporag_query", {"query": ...})`
          * `DUAL_GROUNDING`: returns `[fact_call, calc_call]`
    """

    def _extract_calc_call(clean_text: str, context_ids: List[int]) -> ToolCallSpec:
        # 1. Python fenced code block
        py_match = _PY_FENCE_RE.search(clean_text)
        if py_match and py_match.group(1).strip():
            return ("python_sandbox", {"code": py_match.group(1).strip()})

        # 2. SMT-LIB2 block
        smt_res = _extract_smt2_block(clean_text)
        if smt_res is not None:
            smt_block, decl_vars = smt_res
            return ("z3_solve", {"smt2_or_equations": smt_block, "variables": decl_vars})

        # 3. Multi-clause or variable equations
        z3_eq = _extract_z3_equations(clean_text)
        if z3_eq is not None:
            eq_str, eq_vars = z3_eq
            return ("z3_solve", {"smt2_or_equations": eq_str, "variables": eq_vars})

        # 4. Symbolic/numeric arithmetic expression
        arith_expr = _extract_arithmetic_expression(clean_text)
        if arith_expr is not None:
            return ("sympy_calc", {"expression": arith_expr})

        # Safe fallback if no expression parsed
        if len(context_ids) >= 2:
            fallback_expr = f"{context_ids[-2]} + {context_ids[-1]}"
        else:
            fallback_expr = "0"
        return ("sympy_calc", {"expression": fallback_expr})

    def _extract_fact_call(clean_text: str) -> ToolCallSpec:
        return ("hipporag_query", {"query": _clean_fact_query(clean_text)})

    def _extractor(
        context_ids: List[int],
        alarm_kind: AlarmKind,
    ) -> Union[ToolCallSpec, List[ToolCallSpec]]:
        decoded = _decode_with_tokenizer(tokenizer, context_ids)
        clean_text = _strip_obs_blocks(decoded)

        if alarm_kind == AlarmKind.EXECUTE_CALC:
            return _extract_calc_call(clean_text, context_ids)
        if alarm_kind == AlarmKind.RETRIEVE_FACT:
            return _extract_fact_call(clean_text)
        if alarm_kind == AlarmKind.DUAL_GROUNDING:
            return [_extract_fact_call(clean_text), _extract_calc_call(clean_text, context_ids)]
        return []

    return _extractor


# =============================================================================
# 6. Deterministic Reversible SyntheticTextTokenizer (Lexical Domain Bands)
# =============================================================================

_SYNTH_PIECE_RE = re.compile(
    r"\s*(?:\*\*|//|\d{1,2}|[A-Za-z_][A-Za-z0-9_']*(?:-[A-Za-z0-9_']+)*|[×÷−–—]|[^\sA-Za-z0-9_])|\s+"
)

_NEUTRAL_STOPWORDS: Set[str] = {
    "the", "a", "an", "of", "in", "to", "for", "on", "at", "by", "with",
    "is", "are", "was", "were", "be", "been", "being", "as", "from", "or",
    "and", "it", "its", "that", "this", "these", "those", "into", "onto",
    "over", "under", "between", "through", "during", "after", "before",
    "within", "their", "his", "her", "than", "then", "so", "if", "not",
    "no", "can", "may", "must", "will", "has", "have", "had", "does", "do",
    "did", "obs", "tool", "src", "passage", "answer", "question",
}

_ARITH_LEXICAL_WORDS: Set[str] = {
    "compute", "evaluate", "calculate", "exact", "integer", "residue",
    "remainder", "quotient", "product", "difference", "sum", "total",
    "mod", "modulo", "modular", "gcd", "factorial", "binomial", "sqrt",
    "divmod", "arithmetic", "expression", "combinatorial", "number",
    "theoretic", "numeric", "numerical", "power", "value",
}

_TRIVIA_LEXICAL_WORDS: Set[str] = {
    "who", "which", "where", "when", "what", "whom", "whose", "name",
    "year", "date", "century", "closed-book", "closed", "book", "factual", "recall",
    "lookup", "identify", "documented", "recorded", "verified", "historical",
    "records", "archives", "associated", "corresponds", "launch", "launched",
    "clock", "frequency", "pilot", "supersonic", "completion", "pioneering",
    "advisor", "transistor", "count", "discoverer", "discoverers", "discovery",
    "messier", "host", "planet", "location", "territory", "sealing", "decipherer",
    "conclusion", "central", "span", "length", "route", "impounded", "river",
    "structural", "engineer", "performance", "maiden", "flight", "landing",
    "moon", "first", "message", "lead", "designer", "installation", "site",
    "orbital", "period", "years", "deployment", "shuttle", "constellation",
    "origin", "city", "opening", "statesman", "undersea", "chief", "supplied",
    "experiment", "announcement", "architect", "laboratory", "inauguration",
    "design", "division", "research", "center", "geological", "activity",
    "measured", "quantity", "aerospace", "computing", "astronomy", "history",
    "civil", "engineering", "physics", "spacecraft", "bridge", "tunnel",
    "dam", "viaduct", "canal", "observatory", "telescope", "nebula", "comet",
    "press", "stone", "treaty", "peace", "congress", "mission", "supercomputer",
    "radiation", "background", "boson", "superconductivity", "edition",
}


class SyntheticTextTokenizer:
    """
    Deterministic, lossless, reversible word/piece tokenizer for `--synthetic` CPU testing.

    Maps real English/math/logic text pieces into disjoint token-ID bands based PURELY
    on lexical features (never inspecting split labels), while maintaining a bijective
    ID <-> string table so `.decode(ids, skip_special_tokens=True)` reconstructs exact text
    for `make_real_text_tool_arg_extractor`.

    Token-ID band layout (default `vocab_size=4096`):
      - `[0, 16)`      : special tokens (`<pad>`, `<bos>`, `<eos>`)
      - `[16, 256)`    : neutral stopwords / delimiters / `<obs>` framing symbols
      - `[256, 1536)`  : reasoning / symbolic / deductive lexical tokens & `.`
      - `[1536, 2816)` : factual / encyclopedic / proper-noun lexical tokens & `?`
      - `[2816, 4096)` : numeric / arithmetic / operator lexical tokens & `=`
    """

    BAND_SPECIAL = (0, 16)
    BAND_NEUTRAL = (16, 256)
    BAND_REASON = (256, 1536)
    BAND_TRIVIA = (1536, 2816)
    BAND_ARITH = (2816, 4096)

    def __init__(self, vocab_size: int = 4096) -> None:
        if vocab_size != 4096:
            raise ValueError("SyntheticTextTokenizer requires vocab_size=4096 to match band layout.")
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.special_ids: Set[int] = {0, 1, 2}

        self._piece_to_id: Dict[str, int] = {
            "<pad>": 0,
            "<bos>": 1,
            "<eos>": 2,
        }
        self._id_to_piece: Dict[int, str] = {
            0: "<pad>",
            1: "<bos>",
            2: "<eos>",
        }
        self._next_cursor: Dict[str, int] = {
            "neutral": self.BAND_NEUTRAL[0],
            "reason": self.BAND_REASON[0],
            "trivia": self.BAND_TRIVIA[0],
            "arith": self.BAND_ARITH[0],
        }
        self._band_limits: Dict[str, Tuple[int, int]] = {
            "neutral": self.BAND_NEUTRAL,
            "reason": self.BAND_REASON,
            "trivia": self.BAND_TRIVIA,
            "arith": self.BAND_ARITH,
        }
        # No answer-key stem lexicon pre-population (Issue 2.3 purge).

    @classmethod
    def _classify_piece_band(cls, piece: str, is_first_piece: bool = False) -> str:
        stripped = piece.strip()
        if not stripped:
            return "neutral"

        # Punctuation / operators with clear domain semantics
        if stripped == "?":
            return "trivia"
        if stripped in ("=", "+", "-", "*", "/", "%", "**", "//", "(", ")", "×", "÷", "−", "–", "—"):
            return "arith"
        if stripped == ".":
            return "reason"
        if stripped in (",", ":", ";", "'", '"', "<", ">", "[", "]", "{", "}", "|", "\\", "!", "#"):
            return "neutral"

        # Pure digits -> arithmetic band
        if stripped.isdigit():
            return "arith"

        low = stripped.lower()
        if low in _NEUTRAL_STOPWORDS:
            return "neutral"
        if low in _ARITH_LEXICAL_WORDS:
            return "arith"
        if low in _TRIVIA_LEXICAL_WORDS:
            return "trivia"

        # Capitalized proper noun (mid-sentence or all-caps acronym like ENIAC/COBOL/ARPANET)
        if stripped[0].isupper() and (not is_first_piece or stripped.isupper()):
            return "trivia"

        # Default symbolic/deductive/technical vocabulary -> reason band
        return "reason"

    def _alloc_piece(self, piece: str, band: str) -> int:
        existing = self._piece_to_id.get(piece)
        if existing is not None:
            return existing

        lo, hi = self._band_limits[band]
        cur = self._next_cursor[band]
        if cur >= hi:
            # Overflow fallback: borrow unused neutral/reason slot without losing reversibility
            for alt_band in ("neutral", "reason", "trivia", "arith"):
                alt_lo, alt_hi = self._band_limits[alt_band]
                if self._next_cursor[alt_band] < alt_hi:
                    cur = self._next_cursor[alt_band]
                    self._next_cursor[alt_band] = cur + 1
                    self._piece_to_id[piece] = cur
                    self._id_to_piece[cur] = piece
                    return cur
            raise RuntimeError("SyntheticTextTokenizer vocabulary capacity exceeded.")

        self._next_cursor[band] = cur + 1
        self._piece_to_id[piece] = cur
        self._id_to_piece[cur] = piece
        return cur

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        if not text:
            return [self.bos_token_id] if add_special_tokens else []
        pieces = _SYNTH_PIECE_RE.findall(text)
        ids: List[int] = [self.bos_token_id] if add_special_tokens else []
        for idx, piece in enumerate(pieces):
            existing = self._piece_to_id.get(piece)
            if existing is not None:
                ids.append(existing)
                continue
            band = self._classify_piece_band(piece, is_first_piece=(idx == 0))
            ids.append(self._alloc_piece(piece, band))
        return ids

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        out: List[str] = []
        for raw_tid in token_ids:
            tid = int(raw_tid)
            if skip_special_tokens and tid in self.special_ids:
                continue
            piece = self._id_to_piece.get(tid)
            if piece is not None:
                out.append(piece)
        return "".join(out)

    def __call__(self, text: str) -> List[int]:
        return self.encode(text, add_special_tokens=False)


# =============================================================================
# 7. Synthetic Qwen3.6 MoE Fixture & Physical Packing Round-Trip
# =============================================================================


def build_synthetic_qwen36_model(
    num_layers: int = 8,
    num_experts: int = 32,
    hidden_size: int = 64,
    vocab_size: int = 4096,
) -> Tuple[SyntheticQwen36MoE, ArmstrongConfig]:
    """
    Constructs a miniature `SyntheticQwen36MoE` with clean domain-specialized routing
    aligned with `SyntheticTextTokenizer`'s lexical token bands.
    """
    torch.manual_seed(CALIBRATION_SEED)
    cfg = ArmstrongConfig()
    cfg.substrate = SubstrateConfig(
        hf_repo_id="synthetic/Qwen3.6-35B-A3B-proof2",
        architecture="SyntheticQwen36MoE",
        model_type="synthetic_qwen36_moe",
        num_hidden_layers=num_layers,
        hidden_size=hidden_size,
        num_experts=num_experts,
        num_experts_per_tok=min(4, num_experts),
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        full_attention_interval=4,
        mtp_num_hidden_layers=1,
        max_position_embeddings=2048,
        vocab_size=vocab_size,
    )
    cfg.chap = ChapSurgeryConfig(
        lambda_trivia=1.15,
        lambda_arith=1.25,
        super_expert_top_quantile=0.05,
        min_active_experts_per_layer=8,
        sensory_retention=0.80,
        associative_retention=0.40,
        prefrontal_retention=0.70,
        activation_norm_mode="exact_swiglu",
    )

    model = SyntheticQwen36MoE(cfg.substrate)
    r_lo, r_hi = SyntheticTextTokenizer.BAND_REASON
    t_lo, t_hi = SyntheticTextTokenizer.BAND_TRIVIA
    a_lo, a_hi = SyntheticTextTokenizer.BAND_ARITH

    # Partition 32 experts into 4 orthogonal cortical groups mirroring real Qwen3.6 MoE:
    #   0      : universal SUPER structural/syntactic hub (neutral/stopword tokens; always locked)
    #   1..11  : reasoning experts (11 experts; 1+11=12 <= 13 retained in associative layers)
    #   12..21 : encyclopedic/trivia experts (10 experts -> GHOST_FACT when excised)
    #   22..31 : arithmetic/calculation experts (10 experts -> GHOST_CALC when excised)
    e_super_end = 1                                                  # 0
    e_reason_end = max(e_super_end + 1, (num_experts * 3) // 8)      # 1..11
    e_trivia_end = max(e_reason_end + 1, (num_experts * 11) // 16)   # 12..21

    subspaces = (
        (0, r_lo, 0, 8),           # special + neutral stopwords -> universal SUPER subspace
        (r_lo, r_hi, 8, 26),       # reason lexical band
        (t_lo, t_hi, 26, 45),      # trivia lexical band
        (a_lo, a_hi, 45, 64),      # arith lexical band
    )
    expert_subspaces = (
        (0, e_super_end, 0, 8),
        (e_super_end, e_reason_end, 8, 26),
        (e_reason_end, e_trivia_end, 26, 45),
        (e_trivia_end, num_experts, 45, 64),
    )

    with torch.no_grad():
        # Equal-norm positive-orthant domain subspaces so top-k routing distributes evenly
        # across all experts within each domain while keeping inter-domain dot products near zero.
        model.embed_tokens.weight.normal_(mean=0.0, std=0.01)
        for lo, hi, c0, c1 in subspaces:
            sub = torch.empty((hi - lo, c1 - c0)).uniform_(0.4, 1.0)
            sub = torch.nn.functional.normalize(sub, dim=-1) * 3.0
            model.embed_tokens.weight[lo:hi, c0:c1] = sub

        for layer in model.layers:
            # Standard deep-residual scaling so lexical subspaces stay well-conditioned across layers
            layer["mixer_proj"].weight.normal_(mean=0.0, std=0.01)
            moe = layer["mlp"]
            for exp in moe.experts:
                exp.down_proj.weight.normal_(mean=0.0, std=0.01)
            moe.shared_expert.down_proj.weight.normal_(mean=0.0, std=0.01)
            gate = moe.gate
            gate.weight.normal_(mean=0.0, std=0.01)
            for e0, e1, c0, c1 in expert_subspaces:
                g_sub = torch.empty((e1 - e0, c1 - c0)).uniform_(0.4, 1.0)
                g_sub = torch.nn.functional.normalize(g_sub, dim=-1) * 3.2
                gate.weight[e0:e1, c0:c1] = g_sub

        # Align lm_head lightly with embedding subspaces (no answer-key stem cycle — Issue 2.3 purge).
        model.lm_head.weight.normal_(mean=0.0, std=0.01)
        for lo, hi, c0, c1 in subspaces:
            l_sub = torch.empty((hi - lo, c1 - c0)).uniform_(0.4, 1.0)
            l_sub = torch.nn.functional.normalize(l_sub, dim=-1) * 1.2
            model.lm_head.weight[lo:hi, c0:c1] = l_sub

    model.eval()
    return model, cfg


def _encode_split_rows_to_batches(
    rows: List[Dict[str, Any]],
    tokenizer: Any,
    device: torch.device,
    use_prompt_only: bool = True,
) -> List[torch.Tensor]:
    batches: List[torch.Tensor] = []
    for row in rows:
        text = str(row["prompt"] if use_prompt_only else row.get("text", row["prompt"]))
        if hasattr(tokenizer, "encode"):
            try:
                ids = tokenizer.encode(text, add_special_tokens=False)
            except TypeError:
                ids = tokenizer.encode(text)
        else:
            ids = list(tokenizer(text))
        if not ids:
            ids = [0]
        batches.append(torch.tensor([ids], dtype=torch.long, device=device))
    return batches


def pack_and_reload_synthetic_checkpoint(
    base_model: SyntheticQwen36MoE,
    cfg: ArmstrongConfig,
    chap_splits: Dict[str, List[Dict[str, Any]]],
    tokenizer: SyntheticTextTokenizer,
) -> Tuple[CorticalSubstrate, Dict[str, int]]:
    """
    Runs CHAP saliency profiling on `chap_splits` (seed 1969), saves the unpruned
    model to a temporary directory, physically packs it via `CheckpointSurgicalPacker`,
    and reloads the packed checkpoint via `CorticalSubstrate.from_pruned_checkpoint(...)`.
    """
    from safetensors.torch import save_file

    device = torch.device("cpu")
    base_substrate = CorticalSubstrate(base_model, cfg.substrate)
    profiler = ChapSaliencyProfiler(cfg.substrate, cfg.chap)
    for split_name in ("reason", "trivia", "arith"):
        batches = _encode_split_rows_to_batches(
            chap_splits[split_name], tokenizer=tokenizer, device=device, use_prompt_only=True
        )
        profiler.accumulate_split(base_substrate, batches, split_name)
    laminar_mask = profiler.build_brodmann_mask()

    with tempfile.TemporaryDirectory(prefix="armstrong_proof2_pack_") as tmpdir:
        src_dir = Path(tmpdir) / "unpruned"
        dst_dir = Path(tmpdir) / "pruned"
        src_dir.mkdir(parents=True, exist_ok=True)

        # Save unpruned safetensors + config.json
        sd = {k: v.detach().cpu().contiguous() for k, v in base_model.state_dict().items()}
        save_file(sd, str(src_dir / "model.safetensors"))
        raw_cfg = {
            "model_type": "synthetic_qwen36_moe",
            "architectures": ["SyntheticQwen36MoE"],
            "num_hidden_layers": cfg.substrate.num_hidden_layers,
            "hidden_size": cfg.substrate.hidden_size,
            "num_experts": cfg.substrate.num_experts,
            "num_experts_per_tok": cfg.substrate.num_experts_per_tok,
            "moe_intermediate_size": cfg.substrate.moe_intermediate_size,
            "shared_expert_intermediate_size": cfg.substrate.shared_expert_intermediate_size,
            "full_attention_interval": cfg.substrate.full_attention_interval,
            "mtp_num_hidden_layers": cfg.substrate.mtp_num_hidden_layers,
            "max_position_embeddings": cfg.substrate.max_position_embeddings,
            "vocab_size": cfg.substrate.vocab_size,
        }
        (src_dir / "config.json").write_text(json.dumps(raw_cfg, indent=2), encoding="utf-8")

        packer = CheckpointSurgicalPacker(laminar_mask)
        pack_stats = packer.pack_directory(src_dir, dst_dir)

        pruned_substrate = CorticalSubstrate.from_pruned_checkpoint(
            dst_dir,
            device_map="cpu",
            dtype=torch.float32,
        )

    return pruned_substrate, pack_stats


# =============================================================================
# 8. Answer Scoring, Threshold Calibration & Evaluation Arms
# =============================================================================


_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think\b[^>]*>.*$", re.DOTALL | re.IGNORECASE)
_OBS_CLOSE_RE = re.compile(r"</obs>", re.IGNORECASE)
_OBS_OPEN_RE = re.compile(r"<obs\b", re.IGNORECASE)
_BRAIN_TAG_BLOCK_RE = re.compile(r"<(?:obs|call)\b[^>]*>.*?</(?:obs|call)>", re.DOTALL | re.IGNORECASE)
_INLINE_TAG_RE = re.compile(r"</?(?:cortex|nocicept|branch|verify|obs|call|think)\b[^>]*>", re.IGNORECASE)
_FINAL_ANSWER_RE = re.compile(r"FINAL_ANSWER\s*:\s*(.+)", re.IGNORECASE)
_DATE_RE = re.compile(
    r"^(?:\d{4}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\s+\d{1,2},?\s+\d{4}|\d{1,2}\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{4})$",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"^[+-]?\d+(?:,\d{3})*(?:\.\d+)?(?:\s*%)?$")


def format_prompt_for_chat_model(
    tokenizer: Any,
    prompt: str,
    *,
    enable_thinking: bool = False,
) -> str:
    """Apply tokenizer.apply_chat_template uniformly for chat models (Issue 2.5)."""
    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_fn) and getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": str(prompt)}]
        try:
            return str(
                apply_fn(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=bool(enable_thinking),
                )
            )
        except TypeError:
            return str(apply_fn(messages, tokenize=False, add_generation_prompt=True))
    return str(prompt)


def extract_clean_final_answer(decoded_text: str) -> str:
    """Return ONLY model-emitted tokens strictly after the final </obs> and outside all <think> spans."""
    raw = str(decoded_text or "")
    matches = list(_OBS_CLOSE_RE.finditer(raw))
    if matches:
        raw = raw[matches[-1].end() :]
    else:
        open_m = _OBS_OPEN_RE.search(raw)
        if open_m:
            raw = raw[: open_m.start()]
    cleaned = _THINK_BLOCK_RE.sub(" ", raw)
    # Handle standalone </think> when chat template opened <think> in prompt
    m_close_think = list(re.finditer(r"</\s*think\s*>", cleaned, flags=re.IGNORECASE))
    if m_close_think:
        cleaned = cleaned[m_close_think[-1].end() :]
    cleaned = _UNCLOSED_THINK_RE.sub(" ", cleaned)
    cleaned = _BRAIN_TAG_BLOCK_RE.sub(" ", cleaned)
    cleaned = _INLINE_TAG_RE.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _unwrap_boxed(text: str) -> str:
    s = str(text or "").strip()
    for _ in range(4):
        idx = s.rfind("\\boxed{")
        if idx == -1:
            break
        depth = 0
        start = idx + len("\\boxed{")
        found = False
        for pos in range(start, len(s)):
            ch = s[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                if depth == 0:
                    s = s[start:pos].strip()
                    found = True
                    break
                depth -= 1
        if not found:
            break
    return s


def _extract_boxed_or_final_answer(clean_text: str) -> str:
    """Extract normalized final answer strictly from FINAL_ANSWER: or \\boxed{...}."""
    m_all = list(_FINAL_ANSWER_RE.finditer(clean_text))
    if m_all:
        cand = m_all[-1].group(1).strip().splitlines()[0].strip()
        return _unwrap_boxed(cand) if "\\boxed{" in cand else cand
    if "\\boxed{" in clean_text:
        return _unwrap_boxed(clean_text)
    return ""


def _normalize_numeric_str(text: str) -> str:
    s = str(text or "").strip().strip("$").strip()
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\pi", "pi")
    for _ in range(6):
        m = re.search(r"\\(?:d|t)?frac\s*\{", s)
        if not m:
            break
        def _read_brace(txt: str, open_idx: int) -> Tuple[str, int]:
            depth = 0
            for j in range(open_idx, len(txt)):
                if txt[j] == "{":
                    depth += 1
                elif txt[j] == "}":
                    depth -= 1
                    if depth == 0:
                        return txt[open_idx + 1 : j], j + 1
            return "", -1
        num, nxt = _read_brace(s, m.end() - 1)
        if nxt == -1:
            break
        while nxt < len(s) and s[nxt].isspace():
            nxt += 1
        if nxt >= len(s) or s[nxt] != "{":
            break
        den, end_pos = _read_brace(s, nxt)
        if end_pos == -1:
            break
        s = s[: m.start()] + f"(({num})/({den}))" + s[end_pos:]
    s = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r"sqrt(\1)", s)
    return s


def _sympy_equivalent(pred: str, gold: str) -> bool:
    p_s = _normalize_numeric_str(pred).strip().rstrip(".")
    g_s = _normalize_numeric_str(gold).strip().rstrip(".")
    if not p_s or not g_s:
        return False
    if p_s.lower() == g_s.lower():
        return True
    try:
        import sympy as sp

        ep = sp.sympify(p_s.replace("^", "**"))
        eg = sp.sympify(g_s.replace("^", "**"))
        diff = sp.simplify(ep - eg)
        return bool(diff == 0)
    except Exception:
        return False


def is_simpleqa_answer_eligible(gold_answer: str) -> bool:
    """SimpleQA has no alias list: keep only answers that are a number, a date, or a name of <= 3 words."""
    s = str(gold_answer or "").strip().rstrip(".")
    if not s:
        return False
    if _NUMBER_RE.match(s) or _DATE_RE.match(s):
        return True
    words = [w for w in re.split(r"\s+", s) if w]
    return 1 <= len(words) <= 3


def grade_fact_answer(
    decoded_text: str,
    gold: str,
    aliases: Sequence[str] = (),
) -> bool:
    """Grade factual QA strictly on model-emitted post-</obs> post-</think> FINAL_ANSWER: text vs gold/aliases."""
    clean = extract_clean_final_answer(decoded_text)
    pred = _extract_boxed_or_final_answer(clean)
    if not pred:
        return False
    pred_norm = normalize_example_signature(pred)
    if not pred_norm:
        return False
    accepted = {normalize_example_signature(str(gold))}
    for al in aliases:
        na = normalize_example_signature(str(al))
        if na:
            accepted.add(na)
    accepted.discard("")
    return pred_norm in accepted


def score_answer_grounding(
    expected_target: str,
    decoded_text: str,
    observations: Sequence[str] = (),
    track: str = "reason",
    aliases: Sequence[str] = (),
) -> bool:
    """Model-tokens-only grader (Issues 2.1 & 2.3): NEVER reads injected <obs> observations.

    Evaluates ONLY model-emitted text strictly after the final </obs> and outside <think> blocks.
    """
    _ = observations  # Explicitly ignored: model must emit its own answer after </obs>.
    target = str(expected_target).strip()
    if not target:
        return False

    clean_model_text = extract_clean_final_answer(decoded_text)
    if not clean_model_text:
        return False

    extracted = _extract_boxed_or_final_answer(clean_model_text)
    if track in ("reason", "arith", "math"):
        if extracted and _sympy_equivalent(extracted, target):
            return True
        if track == "arith" and extracted:
            t_clean = _normalize_numeric_str(target).strip()
            e_clean = _normalize_numeric_str(extracted).strip()
            return t_clean == e_clean
        return False

    if track in ("trivia", "fact"):
        if extracted:
            return grade_fact_answer(decoded_text, target, aliases=aliases)
        return False

    # Exact grid / structured fallback
    return normalize_example_signature(extracted or clean_model_text) == normalize_example_signature(target)


def write_per_item_transcripts(
    out_path: Path,
    records: Sequence[Dict[str, Any]],
) -> Path:
    """Persist per-item JSONL transcripts with router/trigger telemetry (Issue 2.10)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out_path


def _resolve_prefill_skip_range(num_layers: int) -> Tuple[int, int]:
    if num_layers >= 36:
        return (24, 36)
    lo = max(1, int(round(0.60 * num_layers)))
    hi = max(lo + 1, min(num_layers, int(round(0.90 * num_layers))))
    return (lo, hi)


def calibrate_checkpoint_sentinel_thresholds(
    pruned_substrate: CorticalSubstrate,
    laminar_mask: BrodmannLaminarMask,
    tokenizer: Any,
    *,
    threshold_cal_seed: int = DEFAULT_SENTINEL_CAL_SEED,
    per_track: int = 20,
    sentinel_filter: bool = True,
    min_youden_j: float = 0.70,
    max_fpr_at_85_tpr: float = 0.15,
    mute_tau: float = 1.01,
    out_path: Optional[Union[str, Path]] = None,
    device: Optional[torch.device] = None,
    eval_seed: Optional[int] = None,
    threshold_splits: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    forbidden_seeds: Sequence[int] = (),
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """
    Reusable live Ghost-Receptor calibrator for packed 40-layer (or synthetic) checkpoints.

    Calibrates all layers directly from `pruned_substrate.ghost_router_weights`
    (`ghost_receptors.safetensors`) on a strictly disjoint `threshold_cal_seed` (default `2026`,
    disjoint from CHAP `1969` and eval seeds `2027..2030`). When `sentinel_filter=True`, any
    layer/modality with `youden_j < min_youden_j` (`0.70`) or `fpr_at_85_tpr > max_fpr_at_85_tpr`
    (`0.15`) has its `tau` muted to `mute_tau` (`1.01`). Atomically writes
    `sentinel_ghost_thresholds.json` to `out_path` when supplied.
    """
    cal_seed = int(threshold_cal_seed)
    validate_eval_seed(cal_seed)
    if eval_seed is not None and cal_seed == int(eval_seed):
        raise ValueError(
            f"threshold_cal_seed ({cal_seed}) must be disjoint from eval_seed ({eval_seed})."
        )
    if cal_seed in {int(s) for s in forbidden_seeds}:
        raise ValueError(
            f"threshold_cal_seed ({cal_seed}) collides with forbidden seeds {sorted(set(forbidden_seeds))}."
        )

    eff_device = device
    if eff_device is None:
        first_p = next(pruned_substrate.model.parameters(), None)
        eff_device = first_p.device if first_p is not None else torch.device("cpu")

    splits = (
        threshold_splits
        if threshold_splits is not None
        else build_disjoint_split_dataset(
            "threshold_calibration",
            per_track=max(1, int(per_track)),
            seed=cal_seed,
        )
    )

    calibrator = GhostAurocCalibrator(
        mask=laminar_mask,
        seed=cal_seed,
        target_tpr=0.85,
        max_fpr=0.10,
        token_pooling="last",
        ghost_router_weights=pruned_substrate.ghost_router_weights,
    )
    split_batches = {
        split_name: _encode_split_rows_to_batches(
            splits[split_name],
            tokenizer=tokenizer,
            device=eff_device,
            use_prompt_only=True,
        )
        for split_name in ("reason", "trivia", "arith")
    }
    cal_report = calibrator.evaluate(pruned_substrate, split_batches)
    thr_dict = build_sentinel_ghost_thresholds(
        cal_report,
        min_youden_j=min_youden_j,
        max_fpr_at_85_tpr=max_fpr_at_85_tpr,
        mute_tau=mute_tau,
        sentinel_filter=sentinel_filter,
    )
    if out_path is not None:
        atomic_write_json(out_path, thr_dict)
    cal_summary = cal_report.to_report_dict().get("overall")
    return thr_dict, cal_summary


def _calibrate_or_load_thresholds(
    pruned_substrate: CorticalSubstrate,
    laminar_mask: BrodmannLaminarMask,
    threshold_splits: Dict[str, List[Dict[str, Any]]],
    tokenizer: Any,
    thresholds_path: Optional[Union[str, Path]],
    eval_seed: int,
    threshold_cal_seed: int,
    is_synthetic: bool,
    device: torch.device,
    *,
    sentinel_filter: bool = False,
    min_youden_j: float = 0.70,
    max_fpr_at_85_tpr: float = 0.15,
    mute_tau: float = 1.01,
    out_sentinel_path: Optional[Union[str, Path]] = None,
) -> Tuple[Dict[str, Any], str, Optional[Dict[str, Any]]]:
    """
    Loads `--thresholds` via `apply_calibrated_thresholds` compatibility check ONLY if:
      - Not `--synthetic`,
      - Not `--sentinel-filter` (which explicitly requests live sentinel calibration),
      - File exists,
      - `num_layers` matches `laminar_mask.num_layers`,
      - `int(thresholds_data.get("seed", -1)) != int(eval_seed)` and `!= CALIBRATION_SEED`.
    Otherwise calibrates thresholds strictly on the disjoint `threshold_calibration` split
    (`seed=threshold_cal_seed`) using `GhostAurocCalibrator` (and applies `--sentinel-filter`
    when enabled, writing `sentinel_ghost_thresholds.json` to `out_sentinel_path`).
    """
    if not is_synthetic and not sentinel_filter and thresholds_path is not None:
        t_path = Path(thresholds_path)
        if t_path.exists():
            data = json.loads(t_path.read_text(encoding="utf-8"))
            file_layers = int(data.get("num_layers", -1))
            file_seed = int(data.get("seed", -1))
            if (
                file_layers == laminar_mask.num_layers
                and file_seed != int(eval_seed)
                and file_seed != CALIBRATION_SEED
                and isinstance(data.get("tau_fact"), dict)
                and isinstance(data.get("tau_calc"), dict)
            ):
                return data, f"loaded:{t_path}", None

    thr_dict, cal_summary = calibrate_checkpoint_sentinel_thresholds(
        pruned_substrate=pruned_substrate,
        laminar_mask=laminar_mask,
        tokenizer=tokenizer,
        threshold_cal_seed=threshold_cal_seed,
        sentinel_filter=sentinel_filter,
        min_youden_j=min_youden_j,
        max_fpr_at_85_tpr=max_fpr_at_85_tpr,
        mute_tau=mute_tau,
        out_path=out_sentinel_path if sentinel_filter else None,
        device=device,
        eval_seed=eval_seed,
        threshold_splits=threshold_splits,
    )
    suffix = "_sentinel_filtered" if sentinel_filter else ""
    return thr_dict, f"calibrated_on_disjoint_seed_{threshold_cal_seed}{suffix}", cal_summary


class _TimedMcpRegistry(McpHotToolRegistry):
    """McpHotToolRegistry wrapper recording exact per-call wall-clock latency in ms."""

    def __init__(self, hipporag: Optional[HippoRagMemory] = None, sandbox_timeout_sec: float = 4.0) -> None:
        super().__init__(hipporag=hipporag, sandbox_timeout_sec=sandbox_timeout_sec)
        self.call_latencies_ms: List[float] = []

    def call(self, name: str, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        try:
            return super().call(name, **kwargs)
        finally:
            self.call_latencies_ms.append((time.perf_counter() - t0) * 1000.0)


def _compute_percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _evaluate_closed_book_arm(
    substrate: CorticalSubstrate,
    laminar_mask: BrodmannLaminarMask,
    eval_splits: Dict[str, List[Dict[str, Any]]],
    tokenizer: Any,
    max_new_tokens: int,
    device: torch.device,
    reason_max_new_tokens: int = 128,
) -> Dict[str, float]:
    """
    Evaluates closed-book greedy decoding (`ghost_interrupts=False`, `max_interrupts=0`)
    using genuine autoregressive forward passes on `substrate`.
    """
    acc = AccGhostMonitor(laminar_mask)
    mtp = MtpFreeEnergyMonitor()
    thalamus = ThalamusSensoryGate(enable_prefill_skip=False)
    titans = TitansSurpriseMemory(hidden_size=substrate.cfg.hidden_size)
    registry = McpHotToolRegistry(hipporag=None)

    decoder = ArmstrongLiveDecoder(
        substrate=substrate,
        cale_runtime=None,
        acc=acc,
        mtp=mtp,
        thalamus=thalamus,
        titans=titans,
        registry=registry,
        tokenizer=tokenizer,
        max_interrupts=0,
        use_cache=True,
        ghost_router_weights={},
    )
    eos_id = getattr(tokenizer, "eos_token_id", None)
    eff_reason_tokens = max(128, int(reason_max_new_tokens), int(max_new_tokens))

    track_scores: Dict[str, float] = {}
    all_hits: List[int] = []
    for track_key, split_name in (("D_reason", "reason"), ("D_trivia", "trivia"), ("D_arith", "arith")):
        hits: List[int] = []
        tok_budget = eff_reason_tokens if split_name == "reason" else int(max_new_tokens)
        for row in eval_splits[split_name]:
            prompt_ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
            if not prompt_ids:
                prompt_ids = [0]
            input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            res = decoder.decode(
                input_ids=input_tensor,
                max_new_tokens=tok_budget,
                eos_token_id=eos_id,
                max_interrupts=0,
                use_cache=True,
            )
            decoded = _decode_with_tokenizer(tokenizer, res.generated_ids)
            ok = score_answer_grounding(
                expected_target=row["target"],
                decoded_text=decoded,
                observations=(),
                track=split_name,
            )
            hits.append(int(ok))
            all_hits.append(int(ok))
        track_scores[track_key] = round(sum(hits) / max(len(hits), 1), 6)

    track_scores["overall"] = round(sum(all_hits) / max(len(all_hits), 1), 6)
    return track_scores


def _evaluate_neuromorphic_arm(
    pruned_substrate: CorticalSubstrate,
    laminar_mask: BrodmannLaminarMask,
    thresholds_dict: Dict[str, Any],
    eval_splits: Dict[str, List[Dict[str, Any]]],
    hipporag: HippoRagMemory,
    tokenizer: Any,
    max_new_tokens: int,
    device: torch.device,
    reason_max_new_tokens: int = 128,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, float]]:
    """
    Evaluates full neuromorphic Ghost-interrupted MCP decoding (`ghost_interrupts=True`,
    `use_cache=True`, `ThalamusSensoryGate(enable_prefill_skip=True)`) via `ArmstrongLiveDecoder`.
    """
    acc = AccGhostMonitor(laminar_mask)
    apply_calibrated_thresholds(acc, thresholds_dict)

    mtp = MtpFreeEnergyMonitor()
    skip_range = _resolve_prefill_skip_range(laminar_mask.num_layers)
    thalamus = ThalamusSensoryGate(
        max_chars=2048,
        enable_prefill_skip=True,
        skip_layer_range=skip_range,
    )
    titans = TitansSurpriseMemory(hidden_size=pruned_substrate.cfg.hidden_size)
    registry = _TimedMcpRegistry(hipporag=hipporag, sandbox_timeout_sec=4.0)
    extractor = make_real_text_tool_arg_extractor(tokenizer)

    decoder = ArmstrongLiveDecoder(
        substrate=pruned_substrate,
        cale_runtime=None,
        acc=acc,
        mtp=mtp,
        thalamus=thalamus,
        titans=titans,
        registry=registry,
        tokenizer=tokenizer,
        tool_arg_extractor=extractor,
        interrupt_cooldown_steps=6,
        max_interrupts=2,
        use_cache=True,
        ghost_router_weights=pruned_substrate.ghost_router_weights,
    )
    eos_id = getattr(tokenizer, "eos_token_id", None)

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    track_scores: Dict[str, Any] = {}
    all_hits: List[int] = []
    total_prefill_skip_invocations = 0
    total_model_emitted_tokens = 0
    total_obs_prefill_latency_ms = 0.0
    total_obs_tool_latency_ms = 0.0
    transcript_rows: List[Dict[str, Any]] = []

    counts_by_kind: Dict[str, int] = {
        AlarmKind.NONE.value: 0,
        AlarmKind.RETRIEVE_FACT.value: 0,
        AlarmKind.EXECUTE_CALC.value: 0,
        AlarmKind.DUAL_GROUNDING.value: 0,
    }
    tp = 0
    fp = 0
    fn = 0
    reason_false_alarms = 0

    t_eval_start = time.perf_counter()
    eff_reason_tokens = max(512, int(reason_max_new_tokens), int(max_new_tokens))

    for track_key, split_name in (("D_reason", "reason"), ("D_trivia", "trivia"), ("D_arith", "arith")):
        hits: List[int] = []
        tok_budget = eff_reason_tokens if split_name == "reason" else int(max_new_tokens)
        for row in eval_splits[split_name]:
            formatted_prompt = format_prompt_for_chat_model(tokenizer, row["prompt"], enable_thinking=False)
            prompt_ids = tokenizer.encode(formatted_prompt, add_special_tokens=False)
            if not prompt_ids:
                prompt_ids = [0]
            input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)

            res: LiveDecodeResult = decoder.decode(
                input_ids=input_tensor,
                max_new_tokens=tok_budget,
                eos_token_id=eos_id,
                use_cache=True,
            )
            total_prefill_skip_invocations += int(decoder.prefill_skip_invocations)
            # Count strictly model-emitted token IDs (excluding pasted <obs> tokens! Issue 2.9)
            emitted_ids = res.model_emitted_token_ids if res.model_emitted_token_ids else res.generated_ids
            total_model_emitted_tokens += len(emitted_ids)
            total_obs_prefill_latency_ms += float(res.obs_prefill_latency_ms)
            total_obs_tool_latency_ms += float(res.obs_tool_latency_ms)

            # Tally Ghost alarm metrics — strict per-modality recall WITHOUT DUAL_GROUNDING wildcard credit!
            if not res.interrupts_triggered:
                counts_by_kind[AlarmKind.NONE.value] += 1
            else:
                for kind in res.interrupts_triggered:
                    counts_by_kind[kind.value] = counts_by_kind.get(kind.value, 0) + 1

            triggered_set = set(res.interrupts_triggered)
            if split_name == "reason":
                if triggered_set:
                    reason_false_alarms += 1
                    fp += 1
            elif split_name == "trivia":
                if AlarmKind.RETRIEVE_FACT in triggered_set:
                    tp += 1
                elif triggered_set:
                    fp += 1
                    fn += 1
                else:
                    fn += 1
            elif split_name == "arith":
                if AlarmKind.EXECUTE_CALC in triggered_set:
                    tp += 1
                elif triggered_set:
                    fp += 1
                    fn += 1
                else:
                    fn += 1

            decoded = _decode_with_tokenizer(tokenizer, res.generated_ids)
            ok = score_answer_grounding(
                expected_target=row["target"],
                decoded_text=decoded,
                track=split_name,
                aliases=row.get("aliases", ()),
            )
            hits.append(int(ok))
            all_hits.append(int(ok))
            transcript_rows.append(
                {
                    "track": track_key,
                    "prompt_ids": list(prompt_ids),
                    "generated_ids": list(emitted_ids),
                    "decoded_text": decoded,
                    "observations": list(res.observations_injected),
                    "trigger_positions": list(res.trigger_positions),
                    "trigger_layers": list(res.trigger_layers),
                    "step_router_telemetry": list(res.step_router_telemetry),
                    "correct": bool(ok),
                    "target": str(row["target"]),
                }
            )

        track_scores[track_key] = round(sum(hits) / max(len(hits), 1), 6)

    total_elapsed_sec = max(time.perf_counter() - t_eval_start, 1e-9)

    track_scores["overall"] = round(sum(all_hits) / max(len(all_hits), 1), 6)
    track_scores["prefill_skip_invocations"] = int(total_prefill_skip_invocations)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    reason_far = reason_false_alarms / max(len(eval_splits["reason"]), 1)

    ghost_alarm_metrics: Dict[str, Any] = {
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "reason_false_alarm_rate": round(reason_far, 6),
        "counts_by_kind": counts_by_kind,
    }

    latencies = registry.call_latencies_ms
    mean_lat = sum(latencies) / len(latencies) if latencies else 0.0
    p95_lat = _compute_percentile(latencies, 95.0)
    tok_per_sec = total_model_emitted_tokens / total_elapsed_sec
    if device.type == "cuda" and torch.cuda.is_available():
        peak_vram_gb = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3), 4)
    else:
        peak_vram_gb = 0.0

    performance: Dict[str, Any] = {
        "mean_interrupt_latency_ms": round(mean_lat, 4),
        "p95_interrupt_latency_ms": round(p95_lat, 4),
        "obs_prefill_latency_ms": round(total_obs_prefill_latency_ms, 4),
        "obs_tool_latency_ms": round(total_obs_tool_latency_ms, 4),
        "model_emitted_tokens": int(total_model_emitted_tokens),
        "tok_per_sec": round(tok_per_sec, 4),
        "peak_vram_gb": peak_vram_gb,
        "transcript_count": len(transcript_rows),
    }
    return track_scores, ghost_alarm_metrics, performance


# =============================================================================
# 9. CLI & End-to-End Proof-2 Orchestration
# =============================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Project Armstrong Proof-2 Real-Weight & Synthetic Packed Checkpoint Verifier "
            "(strictly anti-leakage, physical-newline JSONL, real-text MCP offload)."
        )
    )
    parser.add_argument("--checkpoint-dir", default=None, help="Path to physically packed pruned checkpoint.")
    parser.add_argument("--base-model-dir", default=None, help="Optional unpruned base model directory.")
    parser.add_argument(
        "--thresholds",
        default="artifacts/calibrated_ghost_thresholds.json",
        help="Path to calibrated Ghost-Receptor thresholds JSON.",
    )
    parser.add_argument("--probes-dir", default=None, help="Held-out eval probes directory (D_reason/D_trivia/D_arith.jsonl).")
    parser.add_argument("--threshold-probes-dir", default=None, help="Disjoint threshold-calibration probes directory.")
    parser.add_argument("--chap-probes-dir", default=None, help="Optional CHAP calibration probes directory for overlap audit.")
    parser.add_argument("--corpus-jsonl", default=None, help="Optional independent external encyclopedia corpus JSONL.")
    parser.add_argument("--seed", type=int, default=DEFAULT_EVAL_SEED, help="Held-out eval seed (must != 1969).")
    parser.add_argument(
        "--threshold-calibration-seed",
        type=int,
        default=DEFAULT_THRESHOLD_CAL_SEED,
        help="Disjoint threshold calibration seed (must != 1969 and != --seed).",
    )
    parser.add_argument("--per-track", type=int, default=20, help="Number of evaluation items per track.")
    parser.add_argument("--max-new-tokens", type=int, default=32, help="Maximum greedy tokens per trivia/arith prompt.")
    parser.add_argument(
        "--reason-max-new-tokens",
        type=int,
        default=128,
        help="Minimum greedy decode token budget for D_reason prompts (enforced >= 128; default: 128).",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run fast CPU SyntheticQwen36MoE CHAP -> pack -> reload -> Proof-2 round-trip.",
    )
    parser.add_argument(
        "--enable-omega",
        action="store_true",
        help=(
            "Also evaluate Phase-2 Omega extensions (CASE dynamic-K, MacroBlockRecurrentDepthEngine, "
            "EphemeralTaskLoRA zero-residue, PooledEvolutionarySynthesizer, and 6-track AGI gauntlet)."
        ),
    )
    parser.add_argument(
        "--enable-connectome",
        action="store_true",
        help=(
            "Also evaluate v0.7.0 Brain Layout 2.0 extensions (3D Connectome TRN drift check, "
            "MATRIX_PROPOSER vs CORE_AUDITOR entropy check, Matryoshka <1ms slice check, "
            "and FP64 closed-form ridge residual reduction check)."
        ),
    )
    parser.add_argument(
        "--sentinel-filter",
        action="store_true",
        help=(
            "Live-calibrate all checkpoint layers from ghost_receptors.safetensors on "
            "--threshold-calibration-seed (e.g. 2026) and mute noisy layers whose Youden J < 0.70 "
            "or FPR@85%TPR > 0.15 to tau=1.01, saving sentinel_ghost_thresholds.json to --output-dir."
        ),
    )
    parser.add_argument(
        "--sentinel-min-youden-j",
        type=float,
        default=0.70,
        help="Minimum per-layer Youden J required to keep a Ghost sentinel unmuted (default: 0.70).",
    )
    parser.add_argument(
        "--sentinel-max-fpr85",
        type=float,
        default=0.15,
        help="Maximum per-layer FPR@85%TPR allowed before muting a Ghost sentinel (default: 0.15).",
    )
    parser.add_argument(
        "--sentinel-mute-tau",
        type=float,
        default=1.01,
        help="Muted threshold written for noisy layers failing --sentinel-filter (default: 1.01).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional output directory for sentinel_ghost_thresholds.json and default Proof-2 report.",
    )
    parser.add_argument(
        "--out-sentinel-thresholds",
        default=None,
        help="Optional explicit output path for sentinel_ghost_thresholds.json.",
    )
    parser.add_argument(
        "--out-report",
        "--output-json",
        dest="out_report",
        default=None,
        help="Output path for atomic Proof-2 JSON report (default: <output-dir>/real_weight_proof2_report.json or artifacts/real_weight_proof2_report.json).",
    )
    return parser.parse_args(argv)


def _evaluate_omega_extensions(
    pruned_substrate: CorticalSubstrate,
    eval_splits: Dict[str, List[Dict[str, Any]]],
    tokenizer: Any,
    *,
    seed: int,
    per_track: int,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Evaluates all surviving Phase-2 Omega extensions on `pruned_substrate` and the
    6-track AGI gauntlet (`seed=args.seed`) using `build_omega_solver_hooks(response_cls=SolverResponse)`.
    """
    from armstrong.experimental.case_dynamic_k import CaseDynamicKConfig, CaseDynamicKRouter
    from armstrong.experimental.recurrent_depth import MacroBlockRecurrentDepthEngine
    from armstrong.experimental.ephemeral_ttt import EphemeralTaskLoRA
    from armstrong.rsi import ArmstrongGauntletSolver, SolverResponse, evaluate_gauntlet
    from armstrong.runtime.orchestrator import build_omega_solver_hooks
    from armstrong.experimental.tree_search import PooledEvolutionarySynthesizer
    from armstrong.subcortical.mtp_free_energy import ComputeRegime

    sample_prompts = [row["prompt"] for row in eval_splits["reason"][: max(1, min(4, len(eval_splits["reason"])))]]
    sample_id_tensors: List[torch.Tensor] = []
    for p in sample_prompts:
        ids = tokenizer.encode(p, add_special_tokens=False)
        if not ids:
            ids = [0]
        sample_id_tensors.append(torch.tensor([ids[:16]], dtype=torch.long, device=device))

    # 1. CASE Dynamic-K active-FLOP savings
    k_max = max(2, min(8, int(getattr(pruned_substrate.cfg, "num_experts_per_tok", 8))))
    k_min = 4 if k_max >= 8 else max(1, k_max // 2)
    case_router = CaseDynamicKRouter(
        CaseDynamicKConfig(k_min=k_min, k_max=k_max, eta_case=0.90, seed=CALIBRATION_SEED)
    )
    case_router.set_cognitive_state(
        free_energy_regime=ComputeRegime.SYSTEM1_REFLEX,
        ghost_alarm_active=False,
        epistemic_hunger=0.0,
    )
    case_router.attach_to_substrate(pruned_substrate)
    try:
        with torch.no_grad():
            for inp in sample_id_tensors:
                pruned_substrate.model(inp)
        case_report = case_router.telemetry_report()
    finally:
        case_router.detach()

    # 2. MacroBlockRecurrentDepthEngine KV/DeltaNet cache-isolated unrolling
    rec_engine = MacroBlockRecurrentDepthEngine(
        model=pruned_substrate.model,
        layer_range=(24, 36),
        max_unrolls=3,
        tau_halt=0.05,
    )
    probe_ids = sample_id_tensors[0][:, : max(2, min(6, int(sample_id_tensors[0].shape[1])))]
    with torch.no_grad():
        rec_out1 = rec_engine(probe_ids[:, :-1], use_cache=True, force_unrolls=2)
        rec_out2 = rec_engine(
            probe_ids[:, -1:],
            past_key_values=rec_out1.past_key_values,
            use_cache=True,
            force_unrolls=2,
        )
    rec_finite = bool(torch.isfinite(rec_out1.logits).all().item() and torch.isfinite(rec_out2.logits).all().item())
    cache_seq_len: Optional[int] = None
    if rec_out2.past_key_values is not None and hasattr(rec_out2.past_key_values, "get_seq_length"):
        try:
            cache_seq_len = int(rec_out2.past_key_values.get_seq_length())
        except Exception:
            cache_seq_len = None
    elif isinstance(rec_out2.past_key_values, dict):
        # SyntheticQwen36MoE cache dict
        attn_caches = [
            v for v in rec_out2.past_key_values.values()
            if isinstance(v, dict) and isinstance(v.get("k"), torch.Tensor)
        ]
        if attn_caches:
            cache_seq_len = int(attn_caches[0]["k"].shape[1])
    expected_seq_len = int(probe_ids.shape[1])
    cache_isolated = (cache_seq_len == expected_seq_len) if cache_seq_len is not None else True

    recurrent_report: Dict[str, Any] = {
        "layer_range": list(rec_engine.layer_range),
        "unrolls_step1": int(rec_out1.unrolls_executed),
        "unrolls_step2": int(rec_out2.unrolls_executed),
        "logits_finite": rec_finite,
        "cache_seq_len": cache_seq_len,
        "expected_seq_len": expected_seq_len,
        "cache_isolated": bool(cache_isolated),
    }

    # 3. EphemeralTaskLoRA zero-residue check
    lora = EphemeralTaskLoRA(pruned_substrate.model, rank=min(8, max(2, int(pruned_substrate.cfg.hidden_size // 4))))
    selected_targets = lora._select_target_linears()
    sample_targets = selected_targets[: min(4, len(selected_targets))]
    before_snaps = {
        name: mod.weight.detach().clone().cpu()
        for name, mod in sample_targets
    }
    adapt_losses: List[float] = []
    adapt_mode = "substrate_inner_loop"
    tiny_in = probe_ids[:, : min(3, int(probe_ids.shape[1]))]
    with lora.session():
        try:
            def _loss_fn() -> torch.Tensor:
                out = pruned_substrate.model(tiny_in)
                lgt = out["logits"] if isinstance(out, dict) else out.logits
                return lgt.float().pow(2).mean()

            adapt_losses = lora.adapt(_loss_fn, steps=1, lr=1e-3)
        except Exception:
            adapt_mode = "attach_detach_hook_check"
            with torch.no_grad():
                pruned_substrate.model(tiny_in)

    bitwise_identical = all(
        torch.equal(before_snaps[name], mod.weight.detach().cpu())
        for name, mod in sample_targets
    )
    lingering_hooks = sum(len(mod._forward_hooks) for _, mod in selected_targets)
    ephemeral_report: Dict[str, Any] = {
        "mode": adapt_mode,
        "targets_checked": len(sample_targets),
        "adapt_losses": [round(float(x), 6) for x in adapt_losses],
        "bitwise_identical_weights": bool(bitwise_identical),
        "lingering_hooks": int(lingering_hooks),
        "zero_residue_ok": bool(bitwise_identical and lingering_hooks == 0 and not lora.is_attached),
    }

    # 4. PooledEvolutionarySynthesizer REX complementary parent AST recombination check
    synth = PooledEvolutionarySynthesizer(max_pool_size=24, max_generations=3)
    rex_cases = [(-3, 3), (-1, 1), (0, 1), (4, 5)]

    def _eval_rex(src: str) -> Tuple[int, Tuple[bool, ...], float]:
        ns: Dict[str, Any] = {"__builtins__": {"abs": abs}}
        try:
            exec(compile(src, "<omega_rex>", "exec"), ns, ns)
            fn = ns["solve"]
            passes = tuple(bool(fn(x) == y) for x, y in rex_cases)
            exact = sum(passes)
            return exact, passes, exact / float(len(rex_cases))
        except Exception:
            return 0, tuple(False for _ in rex_cases), 0.0

    rex_res = synth.evolve(
        seed_sources=[
            "def solve(x):\n    return x + 1\n",
            "def solve(x):\n    return -x\n",
        ],
        evaluator=_eval_rex,
        predicates=["x >= 0"],
        entry_name="solve",
        arg_name="x",
    )
    rex_report: Dict[str, Any] = {
        "generations_run": int(rex_res.generations_run),
        "recombinations_accepted": int(rex_res.recombinations_accepted),
        "exact_cases_passed": int(rex_res.best.exact_cases_passed),
        "total_cases": int(rex_res.best.total_cases),
        "rex_exact_solved": bool(rex_res.best.exact_cases_passed == rex_res.best.total_cases),
        "best_origin": str(rex_res.best.origin),
    }

    # 5. 6-track AGI Gauntlet with surviving Phase-2 Omega hooks + v0.4.5 baseline fallback
    omega_hooks = build_omega_solver_hooks(response_cls=SolverResponse)
    omega_solver = ArmstrongGauntletSolver(mode="v0.4.5_control", **omega_hooks)
    gauntlet_report = evaluate_gauntlet(
        omega_solver,
        seed=int(seed),
        per_track=max(1, int(per_track)),
    )
    gauntlet_dict: Dict[str, Any] = {
        "seed": int(gauntlet_report.seed),
        "disclosure_level": str(gauntlet_report.disclosure_level),
        "total_tasks": int(gauntlet_report.total_tasks),
        "total_passed": int(gauntlet_report.total_passed),
        "composite_score": float(gauntlet_report.composite_score),
        "mean_partial_score": float(gauntlet_report.mean_partial_score),
        "ece": float(gauntlet_report.ece),
        "brier": float(gauntlet_report.brier),
        "efficiency_tasks_per_sec": float(gauntlet_report.efficiency_tasks_per_sec),
        "track_scores": dict(gauntlet_report.track_scores),
    }

    return {
        "case_dynamic_k": case_report,
        "recurrent_depth": recurrent_report,
        "ephemeral_task_lora": ephemeral_report,
        "pooled_evolutionary_synthesizer": rex_report,
        "agi_gauntlet_omega": gauntlet_dict,
    }


def _evaluate_connectome_v070(
    pruned_substrate: CorticalSubstrate,
    laminar_mask: BrodmannLaminarMask,
    eval_splits: Dict[str, List[Dict[str, Any]]],
    tokenizer: Any,
    *,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Evaluates v0.7.0 Brain Layout 2.0 extensions non-destructively on `pruned_substrate`:
      1. 3D Connectome TRN lateral-inhibition cross-lobe drift check
      2. `MATRIX_PROPOSER` vs `CORE_AUDITOR` routing entropy check
      3. Matryoshka nested capacity slicing `<1ms` zero-reload switch check
      4. FP64 closed-form Tikhonov ridge residual reduction check (strictly on calibration seed=1969)
    """
    from armstrong.cortex.chap_surgery import LayerMaskSpec
    from armstrong.experimental.connectome_3d import (
        PLASTIC_LOBES,
        Connectome3DTopology,
        FunctionalLobe,
        ThalamicGainConfig,
        ThalamicGainMode,
        ThalamicReticularController,
        measure_cross_lobe_drift,
    )
    from armstrong.experimental.matryoshka_slicing import MatryoshkaSliceRuntime, MatryoshkaSliceTier
    from armstrong.cortex.ridge_compensation import (
        ClosedFormRidgeCompensator,
        RidgeCompensationConfig,
    )

    moe_blocks = pruned_substrate.discover_moe_blocks()
    per_layer_k: Dict[int, int] = {}
    layer_gate_weights: Dict[int, torch.Tensor] = {}
    for l_idx, mlp, gate in moe_blocks:
        w = getattr(gate, "weight", None)
        if isinstance(w, torch.Tensor) and w.ndim == 2:
            per_layer_k[l_idx] = int(w.shape[0])
            layer_gate_weights[l_idx] = w.detach().clone()
        else:
            exps = getattr(mlp, "experts", None)
            per_layer_k[l_idx] = (
                len(exps) if isinstance(exps, nn.ModuleList) else int(laminar_mask.num_experts_per_layer)
            )

    if not per_layer_k:
        raise RuntimeError("_evaluate_connectome_v070 discovered zero MoE blocks on substrate.")

    # Group layers by packed expert count so TRN operates over all uniform layers cleanly
    by_k: Dict[int, List[int]] = {}
    for l_idx, k_l in sorted(per_layer_k.items()):
        by_k.setdefault(k_l, []).append(l_idx)
    k_modal = max(by_k.keys(), key=lambda k: (len(by_k[k]), k))
    uniform_layers = sorted(by_k[k_modal])

    def _build_packed_spec(l_idx: int, k_l: int, max_e: int) -> LayerMaskSpec:
        orig_spec = laminar_mask.layers.get(l_idx)
        super_packed: List[int] = []
        outlier_packed: List[int] = []
        scores = [float(k_l - i) for i in range(max_e)]
        if orig_spec is not None:
            remap = {int(orig_e): idx for idx, orig_e in enumerate(orig_spec.active_experts) if idx < k_l}
            super_packed = sorted({remap[e] for e in orig_spec.super_experts if e in remap})
            outlier_packed = sorted(
                {remap[e] for e in orig_spec.outlier_experts if e in remap and remap[e] not in set(super_packed)}
            )
            for orig_e, new_i in remap.items():
                if 0 <= orig_e < len(orig_spec.chap_scores) and new_i < max_e:
                    scores[new_i] = float(orig_spec.chap_scores[orig_e])
        # Guarantee >= 4 unlocked plastic experts for 4-lobe connectome when k_l >= 5
        max_locked = max(0, k_l - 4)
        if len(super_packed) + len(outlier_packed) > max_locked:
            super_packed = super_packed[:max_locked]
            outlier_packed = outlier_packed[: max(0, max_locked - len(super_packed))]
        return LayerMaskSpec(
            layer_idx=l_idx,
            active_experts=list(range(k_l)),
            super_experts=super_packed,
            outlier_experts=outlier_packed,
            ghost_fact_experts=[],
            ghost_calc_experts=[],
            ghost_dormant_experts=list(range(k_l, max_e)),
            chap_scores=scores,
        )

    packed_uniform_mask = BrodmannLaminarMask(
        model_id=laminar_mask.model_id,
        num_layers=len(per_layer_k),
        num_experts_per_layer=k_modal,
        layers={l_idx: _build_packed_spec(l_idx, k_modal, k_modal) for l_idx in uniform_layers},
    )
    uniform_router_w = {
        l_idx: layer_gate_weights[l_idx]
        for l_idx in uniform_layers
        if l_idx in layer_gate_weights
    }

    # 1. 3D Connectome TRN cross-lobe drift check
    topology = Connectome3DTopology.from_laminar_mask(
        packed_uniform_mask,
        router_weights=uniform_router_w if uniform_router_w else None,
        seed=CALIBRATION_SEED,
    )
    controller = ThalamicReticularController(
        topology=topology,
        config=ThalamicGainConfig(),
        mode=ThalamicGainMode.BALANCED,
    )
    gen = torch.Generator().manual_seed(int(seed))
    vocab_limit = max(8, min(int(getattr(pruned_substrate.cfg, "vocab_size", 128)), 4096))
    lobe_probes: Dict[FunctionalLobe, List[torch.Tensor]] = {
        lb: [torch.randint(1, vocab_limit, (1, 8), generator=gen).to(device=device) for _ in range(2)]
        for lb in PLASTIC_LOBES
    }
    trn_drift = measure_cross_lobe_drift(
        pruned_substrate,
        controller,
        target_lobe=FunctionalLobe.CODE_ALGORITHMIC,
        probe_inputs_by_lobe=lobe_probes,
        perturbation_scale=0.15,
        seed=CALIBRATION_SEED,
    )

    # 2. MATRIX_PROPOSER vs CORE_AUDITOR routing entropy check
    probe_batch = lobe_probes[FunctionalLobe.SPATIAL_GRID][0]
    pruned_substrate.attach_router_hooks(interceptor=controller.make_router_interceptor())
    try:
        with torch.no_grad():
            controller.set_mode(ThalamicGainMode.MATRIX_PROPOSER)
            controller.set_active_lobe_override(None)
            controller.reset_telemetry()
            pruned_substrate.model(probe_batch)
            matrix_entropy = float(controller.mean_routing_entropy())

            controller.set_mode(ThalamicGainMode.CORE_AUDITOR)
            controller.set_active_lobe_override(FunctionalLobe.SPATIAL_GRID)
            controller.reset_telemetry()
            pruned_substrate.model(probe_batch)
            core_entropy = float(controller.mean_routing_entropy())
    finally:
        controller.set_mode(ThalamicGainMode.BALANCED)
        controller.set_active_lobe_override(None)
        pruned_substrate.clear_hooks()

    entropy_check: Dict[str, Any] = {
        "matrix_proposer_entropy": round(matrix_entropy, 6),
        "core_auditor_entropy": round(core_entropy, 6),
        "entropy_delta": round(matrix_entropy - core_entropy, 6),
        "matrix_gt_core": bool(matrix_entropy > core_entropy),
    }

    # 3. Matryoshka <1ms zero-reload slice check across all packed layers
    max_k = max(per_layer_k.values())
    min_k = min(per_layer_k.values())
    packed_all_mask = BrodmannLaminarMask(
        model_id=laminar_mask.model_id,
        num_layers=len(per_layer_k),
        num_experts_per_layer=max_k,
        layers={l_idx: _build_packed_spec(l_idx, k_l, max_k) for l_idx, k_l in sorted(per_layer_k.items())},
    )
    lobe_map = {
        int(l_idx): {lb.value: topology.unlocked_experts_in_lobe(l_idx, lb) for lb in PLASTIC_LOBES}
        for l_idx in sorted(topology.coords)
    }
    eff_top_k = max(1, min(int(getattr(pruned_substrate.cfg, "num_experts_per_tok", 8)), min_k))
    mat_rt = MatryoshkaSliceRuntime(
        laminar_mask=packed_all_mask,
        lobe_map=lobe_map,
        top_k=eff_top_k,
        min_experts_per_layer=eff_top_k,
    )
    mat_rt.attach(pruned_substrate)
    try:
        tiers_cycle = (
            MatryoshkaSliceTier.SLICE_FAST_9P5B,
            MatryoshkaSliceTier.SLICE_MID_12B,
            MatryoshkaSliceTier.SLICE_FULL_22P9B,
        )
        n_switches = 90
        t_sw0 = time.perf_counter()
        for i in range(n_switches):
            mat_rt.set_slice(tiers_cycle[i % 3])
        avg_switch_ms = ((time.perf_counter() - t_sw0) * 1000.0) / float(n_switches)

        mat_rt.reset_telemetry()
        mat_rt.set_slice(MatryoshkaSliceTier.SLICE_FAST_9P5B)
        with torch.no_grad():
            fast_out = pruned_substrate.model(probe_batch)
            fast_logits = fast_out["logits"] if isinstance(fast_out, dict) else fast_out.logits
        mat_rt.set_slice(MatryoshkaSliceTier.SLICE_FULL_22P9B)
        with torch.no_grad():
            full_out = pruned_substrate.model(probe_batch)
            full_logits = full_out["logits"] if isinstance(full_out, dict) else full_out.logits
        mat_logits_finite = bool(
            torch.isfinite(fast_logits).all().item() and torch.isfinite(full_logits).all().item()
        )
        mat_telemetry = mat_rt.telemetry.to_dict()
    finally:
        mat_rt.detach()

    fast_count = mat_rt.get_slice_spec(MatryoshkaSliceTier.SLICE_FAST_9P5B).total_active_experts
    mid_count = mat_rt.get_slice_spec(MatryoshkaSliceTier.SLICE_MID_12B).total_active_experts
    full_count = mat_rt.get_slice_spec(MatryoshkaSliceTier.SLICE_FULL_22P9B).total_active_experts
    nested_monotonic = fast_count <= mid_count <= full_count
    matryoshka_check: Dict[str, Any] = {
        "avg_switch_ms": round(avg_switch_ms, 6),
        "sub_1ms_switch_ok": bool(avg_switch_ms < 1.0),
        "active_experts_by_tier": {
            "SLICE_FAST_9P5B": int(fast_count),
            "SLICE_MID_12B": int(mid_count),
            "SLICE_FULL_22P9B": int(full_count),
        },
        "nested_monotonic": bool(nested_monotonic),
        "logits_finite": bool(mat_logits_finite),
        "telemetry": mat_telemetry,
    }

    # 4. FP64 Closed-Form Ridge residual reduction check (strictly on CALIBRATION_SEED=1969)
    cal_splits = build_disjoint_split_dataset("chap_calibration", per_track=2, seed=CALIBRATION_SEED)
    cal_batches = [
        b[:, :16]
        for b in _encode_split_rows_to_batches(
            cal_splits["reason"], tokenizer=tokenizer, device=device, use_prompt_only=True
        )
    ]
    ridge_comp = ClosedFormRidgeCompensator(
        RidgeCompensationConfig(
            target_mode="shared_expert",
            ridge_lambda=1e-2,
            calibration_seed=CALIBRATION_SEED,
        )
    )
    ridge_rep, _deltas = ridge_comp.compute_shared_expert_deltas_non_destructive(
        pruned_substrate,
        reference_mask_or_fn=mat_rt.get_active_experts_map(MatryoshkaSliceTier.SLICE_FULL_22P9B),
        target_mask_or_fn=mat_rt.get_active_experts_map(MatryoshkaSliceTier.SLICE_FAST_9P5B),
        calibration_input_ids=cal_batches,
    )
    ridge_check: Dict[str, Any] = {
        "calibration_seed": int(ridge_rep.calibration_seed),
        "chosen_step_size": float(ridge_rep.chosen_step_size),
        "mean_residual_mse_before": round(float(ridge_rep.mean_residual_mse_before), 8),
        "mean_residual_mse_after": round(float(ridge_rep.mean_residual_mse_after), 8),
        "residual_mse_reduction_pct": round(float(ridge_rep.residual_mse_reduction_pct), 4),
        "logit_kl_before": round(float(ridge_rep.logit_kl_before), 8),
        "logit_kl_after": round(float(ridge_rep.logit_kl_after), 8),
        "logit_kl_reduction_pct": round(float(ridge_rep.logit_kl_reduction_pct), 4),
        "mtp_kl_preserved": bool(ridge_rep.mtp_kl_preserved),
        "residual_reduced_or_preserved": bool(
            ridge_rep.mean_residual_mse_after <= ridge_rep.mean_residual_mse_before + 1e-12
            and ridge_rep.mtp_kl_preserved
        ),
    }

    passed = bool(
        trn_drift.get("weights_restored", False)
        and trn_drift.get("trn_reduces_drift_vs_balanced", False)
        and entropy_check["matrix_gt_core"]
        and matryoshka_check["sub_1ms_switch_ok"]
        and matryoshka_check["nested_monotonic"]
        and matryoshka_check["logits_finite"]
        and ridge_check["residual_reduced_or_preserved"]
    )
    return {
        "passed": passed,
        "uniform_connectome_layers": uniform_layers,
        "k_modal": int(k_modal),
        "trn_cross_lobe_drift": trn_drift,
        "thalamic_entropy_check": entropy_check,
        "matryoshka_slice_check": matryoshka_check,
        "ridge_compensation_check": ridge_check,
    }


def run_proof2_verification(args: argparse.Namespace) -> Dict[str, Any]:
    # 1. Strict seed hygiene gate
    validate_proof2_seeds(args.seed, args.threshold_calibration_seed)

    if not args.synthetic and not args.checkpoint_dir:
        raise ValueError(
            "Must specify either `--synthetic` (CPU round-trip) or `--checkpoint-dir <path>`."
        )

    per_track = max(1, int(args.per_track))
    max_new_tokens = max(1, int(args.max_new_tokens))
    reason_max_new_tokens = max(128, int(getattr(args, "reason_max_new_tokens", 128)), max_new_tokens)

    # 2. Load or build strictly disjoint splits
    eval_splits = (
        load_probe_splits_dir(args.probes_dir, per_track=per_track)
        if args.probes_dir
        else build_disjoint_split_dataset("proof2_eval", per_track=per_track, seed=args.seed)
    )
    threshold_splits = (
        load_probe_splits_dir(args.threshold_probes_dir, per_track=per_track)
        if args.threshold_probes_dir
        else build_disjoint_split_dataset(
            "threshold_calibration",
            per_track=per_track,
            seed=args.threshold_calibration_seed,
        )
    )
    chap_splits: Optional[Dict[str, List[Dict[str, Any]]]]
    if args.chap_probes_dir:
        chap_splits = load_probe_splits_dir(args.chap_probes_dir, per_track=per_track)
    elif args.synthetic:
        chap_splits = build_disjoint_split_dataset(
            "chap_calibration", per_track=per_track, seed=CALIBRATION_SEED
        )
    else:
        chap_splits = None

    # 3. Build independent reference encyclopedia HippoRAG corpus (ZERO eval leakage)
    hipporag = build_independent_hipporag_corpus(corpus_jsonl=args.corpus_jsonl)

    # 4. Run example-level split & corpus overlap audit (raises ValueError on ANY overlap > 0)
    overlap_audit = verify_zero_split_overlap(
        chap_splits=chap_splits,
        threshold_splits=threshold_splits,
        eval_splits=eval_splits,
        hipporag_memory=hipporag,
    )

    pack_stats: Optional[Dict[str, int]] = None
    unpruned_base_scores: Optional[Dict[str, float]] = None

    if args.synthetic:
        device = torch.device("cpu")
        eval_env = "synthetic_cpu"
        tokenizer: Any = SyntheticTextTokenizer(vocab_size=4096)
        base_model, synth_cfg = build_synthetic_qwen36_model(
            num_layers=8,
            num_experts=32,
            hidden_size=64,
            vocab_size=4096,
        )
        # Keep an intact unpruned copy for genuine CPU base-model evaluation
        unpruned_model_copy = copy.deepcopy(base_model)
        unpruned_model_copy.eval()

        assert chap_splits is not None
        pruned_substrate, pack_stats = pack_and_reload_synthetic_checkpoint(
            base_model=base_model,
            cfg=synth_cfg,
            chap_splits=chap_splits,
            tokenizer=tokenizer,
        )
        laminar_mask = pruned_substrate.laminar_mask
        if laminar_mask is None:
            raise RuntimeError("Reloaded synthetic pruned checkpoint is missing laminar_mask.")

        unpruned_substrate = CorticalSubstrate(unpruned_model_copy, synth_cfg.substrate)
        unpruned_base_scores = _evaluate_closed_book_arm(
            substrate=unpruned_substrate,
            laminar_mask=laminar_mask,
            eval_splits=eval_splits,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            device=device,
            reason_max_new_tokens=reason_max_new_tokens,
        )
        del unpruned_substrate, unpruned_model_copy, base_model
        gc.collect()
    else:
        import transformers

        device_str = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(device_str)
        eval_env = f"real_checkpoint_{device_str}"
        ckpt_dir = Path(args.checkpoint_dir)

        tokenizer = transformers.AutoTokenizer.from_pretrained(str(ckpt_dir), trust_remote_code=True)
        if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token", None) is not None:
            tokenizer.pad_token = tokenizer.eos_token

        pruned_substrate = CorticalSubstrate.from_pruned_checkpoint(
            ckpt_dir,
            device_map="auto" if device_str == "cuda" else "cpu",
            dtype=torch.bfloat16 if device_str == "cuda" else torch.float32,
        )
        laminar_mask = pruned_substrate.laminar_mask
        if laminar_mask is None:
            mask_candidate = ckpt_dir / "armstrong_laminar_mask.json"
            if not mask_candidate.exists():
                raise FileNotFoundError(
                    f"Pruned checkpoint missing armstrong_laminar_mask.json in {ckpt_dir}."
                )
            laminar_mask = BrodmannLaminarMask.load_json(mask_candidate)
            pruned_substrate.laminar_mask = laminar_mask

        if not pruned_substrate.ghost_router_weights:
            raise RuntimeError(
                f"Pruned checkpoint in {ckpt_dir} has no ghost_receptors.safetensors loaded."
            )

    # 5. Calibrate or load disjoint Ghost-Receptor thresholds
    sentinel_filter = bool(getattr(args, "sentinel_filter", False))
    output_dir_arg = getattr(args, "output_dir", None)
    out_sentinel_arg = getattr(args, "out_sentinel_thresholds", None)
    out_sentinel_path: Optional[Path] = None
    if out_sentinel_arg:
        out_sentinel_path = Path(out_sentinel_arg)
    elif sentinel_filter and output_dir_arg:
        out_sentinel_path = Path(output_dir_arg) / "sentinel_ghost_thresholds.json"

    thresholds_dict, threshold_source, calibration_auroc = _calibrate_or_load_thresholds(
        pruned_substrate=pruned_substrate,
        laminar_mask=laminar_mask,
        threshold_splits=threshold_splits,
        tokenizer=tokenizer,
        thresholds_path=args.thresholds,
        eval_seed=args.seed,
        threshold_cal_seed=args.threshold_calibration_seed,
        is_synthetic=bool(args.synthetic),
        device=device,
        sentinel_filter=sentinel_filter,
        min_youden_j=float(getattr(args, "sentinel_min_youden_j", 0.70)),
        max_fpr_at_85_tpr=float(getattr(args, "sentinel_max_fpr85", 0.15)),
        mute_tau=float(getattr(args, "sentinel_mute_tau", 1.01)),
        out_sentinel_path=out_sentinel_path,
    )

    # 6. Evaluate closed-book pruned arm (`ghost_interrupts=False`)
    closed_book_pruned = _evaluate_closed_book_arm(
        substrate=pruned_substrate,
        laminar_mask=laminar_mask,
        eval_splits=eval_splits,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        device=device,
        reason_max_new_tokens=reason_max_new_tokens,
    )

    # 7. Evaluate full neuromorphic Ghost-interrupted MCP arm (`ghost_interrupts=True`)
    neuromorphic_tool_pruned, ghost_alarm_metrics, performance = _evaluate_neuromorphic_arm(
        pruned_substrate=pruned_substrate,
        laminar_mask=laminar_mask,
        thresholds_dict=thresholds_dict,
        eval_splits=eval_splits,
        hipporag=hipporag,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        device=device,
        reason_max_new_tokens=reason_max_new_tokens,
    )

    # 7b. Optional Phase-2 Omega extensions & 6-track AGI gauntlet verification
    omega_verification: Optional[Dict[str, Any]] = None
    if bool(getattr(args, "enable_omega", False)):
        omega_verification = _evaluate_omega_extensions(
            pruned_substrate=pruned_substrate,
            eval_splits=eval_splits,
            tokenizer=tokenizer,
            seed=int(args.seed),
            per_track=per_track,
            device=device,
        )

    # 7c. Optional v0.7.0 Brain Layout 2.0 Connectome / TRN / Matryoshka / Ridge verification
    connectome_v070: Optional[Dict[str, Any]] = None
    if bool(getattr(args, "enable_connectome", False)):
        connectome_v070 = _evaluate_connectome_v070(
            pruned_substrate=pruned_substrate,
            laminar_mask=laminar_mask,
            eval_splits=eval_splits,
            tokenizer=tokenizer,
            seed=int(args.seed),
            device=device,
        )

    # 8. Optional unpruned base model evaluation in real checkpoint mode
    if not args.synthetic and args.base_model_dir:
        import transformers

        del pruned_substrate
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        loader_cls = getattr(transformers, "AutoModelForMultimodalLM", transformers.AutoModelForCausalLM)
        base_model = loader_cls.from_pretrained(
            str(args.base_model_dir),
            torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            device_map="auto" if device.type == "cuda" else None,
            trust_remote_code=True,
        )
        base_model.eval()
        base_cfg = SubstrateConfig(
            hf_repo_id=str(args.base_model_dir),
            num_hidden_layers=laminar_mask.num_layers,
            num_experts=laminar_mask.num_experts_per_layer,
        )
        base_substrate = CorticalSubstrate(base_model, base_cfg)
        unpruned_base_scores = _evaluate_closed_book_arm(
            substrate=base_substrate,
            laminar_mask=laminar_mask,
            eval_splits=eval_splits,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            device=device,
        )
        del base_substrate, base_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        del pruned_substrate
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    delta_tool_vs_closed = round(
        float(neuromorphic_tool_pruned["overall"]) - float(closed_book_pruned["overall"]),
        6,
    )
    delta_pruned_tool_vs_unpruned: Optional[float] = (
        round(
            float(neuromorphic_tool_pruned["overall"]) - float(unpruned_base_scores["overall"]),
            6,
        )
        if unpruned_base_scores is not None
        else None
    )
    d_reason_neuro = float(neuromorphic_tool_pruned["D_reason"])
    d_trivia_neuro = float(neuromorphic_tool_pruned["D_trivia"])
    d_arith_neuro = float(neuromorphic_tool_pruned["D_arith"])
    reason_far = float(ghost_alarm_metrics["reason_false_alarm_rate"])
    proof2_composite_score = round(
        0.25 * d_reason_neuro
        + 0.25 * (1.0 - reason_far)
        + 0.25 * d_trivia_neuro
        + 0.25 * d_arith_neuro,
        6,
    )
    overall_passed = bool(
        d_reason_neuro > 0.0
        and reason_far <= 0.10
        and delta_tool_vs_closed > 0.0
    )

    report: Dict[str, Any] = {
        "evaluation_environment": eval_env,
        "timestamp_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "seed": int(args.seed),
        "threshold_calibration_seed": int(args.threshold_calibration_seed),
        "per_track": per_track,
        "max_new_tokens": max_new_tokens,
        "reason_max_new_tokens": reason_max_new_tokens,
        "threshold_source": threshold_source,
        "overlap_audit": overlap_audit,
        "closed_book_pruned": closed_book_pruned,
        "neuromorphic_tool_pruned": neuromorphic_tool_pruned,
        "unpruned_base": unpruned_base_scores,
        "proof2_deltas": {
            "delta_tool_vs_closed": delta_tool_vs_closed,
            "delta_pruned_tool_vs_unpruned": delta_pruned_tool_vs_unpruned,
        },
        "proof2_composite_score": proof2_composite_score,
        "overall_passed": overall_passed,
        "ghost_alarm_metrics": ghost_alarm_metrics,
        "performance": performance,
    }
    if pack_stats is not None:
        report["synthetic_pack_stats"] = pack_stats
    if calibration_auroc is not None:
        report["threshold_calibration_auroc"] = calibration_auroc
    if sentinel_filter:
        report["sentinel_ghost_calibration"] = {
            "sentinel_filter_applied": True,
            "threshold_calibration_seed": int(args.threshold_calibration_seed),
            "num_layers": int(thresholds_dict.get("num_layers", laminar_mask.num_layers)),
            "min_youden_j": float(getattr(args, "sentinel_min_youden_j", 0.70)),
            "max_fpr_at_85_tpr": float(getattr(args, "sentinel_max_fpr85", 0.15)),
            "mute_tau": float(getattr(args, "sentinel_mute_tau", 1.01)),
            "muted_fact_layers": list(thresholds_dict.get("muted_fact_layers", [])),
            "muted_calc_layers": list(thresholds_dict.get("muted_calc_layers", [])),
            "active_fact_layers": list(thresholds_dict.get("active_fact_layers", [])),
            "active_calc_layers": list(thresholds_dict.get("active_calc_layers", [])),
            "out_sentinel_thresholds": str(out_sentinel_path) if out_sentinel_path is not None else None,
        }
    if omega_verification is not None:
        report["omega_verification"] = omega_verification
    if connectome_v070 is not None:
        report["connectome_v070"] = connectome_v070

    resolved_out_report = (
        args.out_report
        if args.out_report
        else (
            str(Path(output_dir_arg) / "real_weight_proof2_report.json")
            if output_dir_arg
            else "artifacts/real_weight_proof2_report.json"
        )
    )
    out_path = atomic_write_json(resolved_out_report, report)
    print(f"[Armstrong Proof-2] Saved atomic report -> {out_path}")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    run_proof2_verification(args)


if __name__ == "__main__":
    main()
