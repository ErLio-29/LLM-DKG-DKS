from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .tep_raw import N_VARS

def anonymized_prompt_sample_id(sample_id: str) -> str:

    digest = hashlib.sha256(str(sample_id).encode("utf-8")).digest()
    return f"s{int.from_bytes(digest[:2], 'big') % 10000:04d}"

PROMPT_RAW_TS_PIKG_CHAR_BUDGET = 120_000

def format_num(x: float) -> str:

    v = float(x)
    if not np.isfinite(v):
        return "not-a-number"
    ax = abs(v)
    if ax == 0.0:
        return "0"
    if ax >= 1000 or (ax < 1e-3 and ax > 0):
        s = f"{v:.6g}"
    else:
        s = f"{v:.6g}"
    if "e" in s or "E" in s:
        return s
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s or "0"

def triple_to_sentence(h: str, rel: str, t: str) -> str:
    rel_l = rel.replace("_", " ").strip()
    rl = rel_l.lower()
    if rl in {"state", "state of", "state_of"}:
        if h.startswith("x"):
            return f"{h} is a measured state of {t}"
        return f"{t} is a measured state of {h}"
    if rl == "output":
        if h.startswith("x"):
            return f"{h} is an output of {t}"
        return f"{h} outputs toward {t}"
    if rl in {"input", "feeds", "feed"}:
        return f"{h} feeds into {t}"
    if rl in {"part_of", "part of"}:
        return f"{h} is part of {t}"
    if rl in {"connected_to", "connected to", "connects"}:
        return f"{h} is connected to {t}"
    if rl in {"controls", "control"}:
        return f"{h} controls {t}"
    if rl in {"affects", "affect", "influences"}:
        return f"{h} affects {t}"
    return f"{h} {rel_l} {t}"

def all_pikg_sentences(triples: Sequence[Tuple[str, str, str]]) -> List[str]:
    sents: List[str] = []
    seen = set()
    for h, rel, t in triples:
        key = (str(h).strip().lower(), str(rel).strip().lower(), str(t).strip().lower())
        if key in seen:
            continue
        seen.add(key)
        s = triple_to_sentence(str(h).strip(), str(rel).strip(), str(t).strip())
        if not s.endswith("."):
            s += "."

        if s.lower() in {x.lower() for x in sents}:
            continue
        sents.append(s)
    return sents

def narrate_var_trajectory(
    *,
    name: str,
    description: str,
    unit: str,
    series: np.ndarray,
) -> str:
    x = np.asarray(series, dtype=np.float64).reshape(-1)
    unit_bit = f", measured in {unit}," if unit else ","
    desc = description.strip() or name
    n = len(x)
    clauses = [f"time {t} equals {format_num(x[t])}" for t in range(n)]

    if n == 1:
        body = clauses[0]
    elif n == 2:
        body = f"{clauses[0]}, and {clauses[1]}"
    else:
        body = ", ".join(clauses[:-1]) + f", and {clauses[-1]}"
    return (
        f"For variable {name} ({desc}){unit_bit} successive readings inside this "
        f"sliding window are told in chronological order: {body}."
    )

@dataclass
class PromptRawTsPikgResult:
    prompt: str
    sample_id: str
    window_id: int
    window_size: int
    window_start: int
    n_chars: int
    n_pikg: int
    n_points: int
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def prompt_a(self) -> str:
        return self.prompt

    @property
    def prompt_r(self) -> str:

        return self.prompt

def build_prompt_raw_ts_pikg(
    *,
    sample_id: str,
    window_id: int,
    window_size: int,
    window_start: int,
    window: np.ndarray,
    var_meta: Sequence[Dict[str, str]],
    triples: Sequence[Tuple[str, str, str]],
    early_w: int = 10,
) -> PromptRawTsPikgResult:
    w = np.asarray(window, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] != N_VARS:
        raise ValueError(f"expected (T,{N_VARS}), got {w.shape}")
    t_len = int(w.shape[0])
    early = int(window_start) < int(early_w)

    intro = (
        f"This is TEP sample {anonymized_prompt_sample_id(sample_id)}: a sliding window of length {window_size} "
        f"starting at absolute time index {window_start} "
        f"(window id {window_id}). "
        + (
            "This is an early window, so fault signatures may still be forming. "
            if early
            else "This window sits deeper in the run, so deviations may already be mature. "
        )
        + "Below, every process-variable reading inside the window is told point by point "
        "in natural language, and the complete process knowledge graph is given as "
        "natural-language facts. Do not invent measurements or relations."
    )

    pikg_sents = all_pikg_sentences(triples)
    pikg_block = (
        "The process knowledge graph provides the following complete set of "
        "natural-language facts, covering all recorded PSKG relations. "
        + " ".join(pikg_sents)
    )

    traj_header = (
        "The raw sensor trajectories for all fifty-two process variables in this "
        "same sliding window follow. Each variable is described chronologically "
        "from the earliest window-local time index to the latest, with every "
        "individual reading stated in prose."
    )
    traj_paras: List[str] = []
    for j in range(N_VARS):
        meta = var_meta[j] if j < len(var_meta) else {"name": f"x{j+1}", "description": f"x{j+1}", "unit": ""}
        traj_paras.append(
            narrate_var_trajectory(
                name=str(meta.get("name") or f"x{j+1}"),
                description=str(meta.get("description") or f"x{j+1}"),
                unit=str(meta.get("unit") or "").strip(),
                series=w[:, j],
            )
        )

    closing = (
        "Encode this full-window point-by-point numerical narrative together with "
        "the complete PSKG facts for cross-modal fusion with the frozen "
        "knowledge-graph diagnosis scores. Keep the closed-set fault labels in mind; "
        "do not drop any allowed class from consideration."
    )

    text = "\n".join([intro, pikg_block, traj_header, *traj_paras, closing])

    return PromptRawTsPikgResult(
        prompt=text,
        sample_id=sample_id,
        window_id=int(window_id),
        window_size=int(window_size),
        window_start=int(window_start),
        n_chars=len(text),
        n_pikg=len(pikg_sents),
        n_points=int(t_len * N_VARS),
        meta={
            "scheme": "prompt_raw_ts_nl_full_pikg",
            "early": early,
            "n_vars": N_VARS,
            "T": t_len,
            "char_budget_soft": PROMPT_RAW_TS_PIKG_CHAR_BUDGET,
            "over_soft_budget": len(text) > PROMPT_RAW_TS_PIKG_CHAR_BUDGET,
        },
    )
