from __future__ import annotations

FAULT_NAMES = {0: "Normal", **{i: f"IDV({i})" for i in range(1, 22)}}
FAULT_IDS = sorted(FAULT_NAMES)

def fault_name(fid: int) -> str:
    fid = int(fid)
    if fid not in FAULT_NAMES:
        raise ValueError(f"Unknown TEP fault id: {fid}")
    return FAULT_NAMES[fid]

def is_fault(fid: int) -> bool:
    return int(fid) != 0

def fault_node_id(fid: int) -> str:
    return f"fault_{int(fid):02d}"
