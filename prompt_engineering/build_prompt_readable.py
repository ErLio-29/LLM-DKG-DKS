from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(ROOT))

from Models.kg_path_pack import load_triples
from Models.label_set import is_allowed_fault
from Models.prompt_scalar_pikg_faults import (
    PROMPT_SCHEMES,
    baseline_scalar_stats,
    build_prompt_variant,
    load_official_fault_catalog,
)
from Models.tep_raw import WindowIndex, load_d00_baseline_series, parse_sample_id
from Models.trend_contrast import load_unit_links, load_variable_meta

def default_out_dir(scheme: str) -> Path:
    return (
        ROOT
        / "outputs"
        / "FeatureKG_PIKG_LLM"
        / "narrate"
        / "prompts_readable"
        / scheme
    )

def _default_paths(scheme: str) -> Dict[str, Path]:
    return {
        "tep": ROOT / "datasets" / "data_tep" / "TEP-dataset",
        "preprocessed": ROOT / "datasets" / "preprocessed_tep",
        "intro": ROOT / "datasets" / "data_tep" / "TEP-Introduction.csv",
        "tep_simple": ROOT / "datasets" / "data_tep" / "tep_simple.txt",
        "triples": ROOT / "datasets" / "data_tep" / "triples.csv",
        "evidence": ROOT / "outputs" / "FeatureKG_PIKG" / "KG_RAG_Evidence" / "e17a_featurekg",
        "out": default_out_dir(scheme),
    }

def load_evidence_sids(evidence_dir: Path, split: str) -> List[str]:
    path = evidence_dir / f"{split}_featurekg_evidence.jsonl"
    sids: List[str] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if not is_allowed_fault(int(row["fault_id"])):
                continue
            sids.append(str(row["sample_id"]))
    return sorted(sids)

def build_split(
    *,
    scheme: str,
    split: str,
    paths: Dict[str, Path],
    write_txt: bool,
    sample_id: Optional[str],
    max_samples: int,
    baseline_source: str,
) -> Dict[str, Any]:
    pre_dir = paths["preprocessed"] / ("train" if split == "train" else "test")
    index = WindowIndex(pre_dir, paths["tep"])
    var_meta = load_variable_meta(paths["intro"])
    triples = load_triples(paths["triples"])
    fault_catalog = load_official_fault_catalog(paths["intro"])
    unit_links = load_unit_links(paths["tep_simple"])
    series = load_d00_baseline_series(paths["tep"], source=baseline_source)
    base_mu, base_sd = baseline_scalar_stats(series)

    out_dir = paths["out"]
    out_dir.mkdir(parents=True, exist_ok=True)
    txt_dir = out_dir / "txt" / split
    if write_txt:
        txt_dir.mkdir(parents=True, exist_ok=True)

    sids = [sample_id] if sample_id else load_evidence_sids(paths["evidence"], split)
    if max_samples > 0:
        sids = sids[:max_samples]

    rows: List[Dict[str, Any]] = []
    n_chars: List[int] = []
    for i, sid in enumerate(sids):
        win, fault_id, wsize, start = index.get_window(sid)
        if not is_allowed_fault(int(fault_id)):
            continue
        _, wid = parse_sample_id(sid)
        result = build_prompt_variant(
            scheme=scheme,
            sample_id=sid,
            window_id=wid,
            window_size=wsize,
            window_start=start,
            window=win,
            var_meta=var_meta,
            triples=triples,
            fault_catalog=fault_catalog,
            base_mu=base_mu,
            base_sd=base_sd,
            unit_links=unit_links,
        )
        row = {
            "sample_id": sid,
            "split": split,
            "fault_id": int(fault_id),
            "window_id": int(wid),
            "window_size": int(wsize),
            "window_start": int(start),
            "early": bool(result.meta.get("early")),
            "prompt_a": result.prompt,
            "prompt_r": result.prompt,
            "prompt_s": "",
            "n_chars": result.n_chars,
            "n_pikg": result.n_pikg,
            "n_fault_defs": result.n_fault_defs,
            "meta": result.meta,
            "scheme": scheme,
            "baseline_source": baseline_source,
        }
        rows.append(row)
        n_chars.append(result.n_chars)
        if write_txt:
            (txt_dir / f"{sid}.txt").write_text(result.prompt + "\n", encoding="utf-8")
        if (i + 1) % 50 == 0:
            print(f"[{scheme}/{split}] {i+1}/{len(sids)} mean_chars={sum(n_chars)/len(n_chars):.0f}", flush=True)

    jsonl_path = out_dir / f"{split}.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "split": split,
        "n": len(rows),
        "out": str(jsonl_path),
        "txt_dir": str(txt_dir) if write_txt else None,
        "mean_chars": float(sum(n_chars) / max(len(n_chars), 1)),
        "max_chars": int(max(n_chars) if n_chars else 0),
        "min_chars": int(min(n_chars) if n_chars else 0),
        "n_pikg": int(rows[0]["n_pikg"]) if rows else 0,
        "n_fault_defs": int(rows[0]["n_fault_defs"]) if rows else 0,
        "scheme": scheme,
    }
    return summary

def run_build(scheme: str, argv: Optional[List[str]] = None) -> None:
    if scheme not in PROMPT_SCHEMES:
        raise SystemExit(f"unknown scheme={scheme}; expected {PROMPT_SCHEMES}")
    paths = _default_paths(scheme)
    ap = argparse.ArgumentParser(description=f"Build {scheme}/ under prompts_readable/")
    ap.add_argument("--split", choices=("train", "test", "both"), default="both")
    ap.add_argument("--tep-dir", type=Path, default=paths["tep"])
    ap.add_argument("--preprocessed", type=Path, default=paths["preprocessed"])
    ap.add_argument("--intro", type=Path, default=paths["intro"])
    ap.add_argument("--tep-simple", type=Path, default=paths["tep_simple"])
    ap.add_argument("--triples", type=Path, default=paths["triples"])
    ap.add_argument("--evidence-dir", type=Path, default=paths["evidence"])
    ap.add_argument("--out-dir", type=Path, default=paths["out"])
    ap.add_argument("--baseline", default="train_d00", choices=("train_d00", "test_d00"))
    ap.add_argument("--write-txt", action="store_true", default=True)
    ap.add_argument("--no-write-txt", action="store_true")
    ap.add_argument("--sample-id", default=None)
    ap.add_argument("--max-samples", type=int, default=0)
    args = ap.parse_args(argv)

    p = {
        "tep": args.tep_dir,
        "preprocessed": args.preprocessed,
        "intro": args.intro,
        "tep_simple": args.tep_simple,
        "triples": args.triples,
        "evidence": args.evidence_dir,
        "out": args.out_dir,
    }
    if not args.no_write_txt:
        for sp in ("train", "test"):
            td = args.out_dir / "txt" / sp
            if td.exists():
                for f in td.glob("*.txt"):
                    f.unlink()

    splits = ["train", "test"] if args.split == "both" else [args.split]
    meta = {"summaries": [], "scheme": scheme}
    for sp in splits:
        s = build_split(
            scheme=scheme,
            split=sp,
            paths=p,
            write_txt=bool(args.write_txt and not args.no_write_txt),
            sample_id=args.sample_id,
            max_samples=args.max_samples,
            baseline_source=args.baseline,
        )
        meta["summaries"].append(s)
        print(json.dumps(s, ensure_ascii=False), flush=True)
    (args.out_dir / "build_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--scheme",
        choices=PROMPT_SCHEMES,
        required=True,
        help="Which prompt variant to write under prompts_readable/<scheme>/",
    )
    args, rest = ap.parse_known_args()
    run_build(args.scheme, rest)

if __name__ == "__main__":
    main()
