from __future__ import annotations

from typing import Dict, List, Tuple

MFF_FAULT_INTERVALS: Dict[str, List[Tuple[int, int]]] = {
    "Set1_1": [(1566, 5181)],
    "Set1_2": [(657, 3777)],
    "Set1_3": [(691, 3691)],
    "Set2_1": [(2244, 6616)],
    "Set2_2": [(476, 2656)],
    "Set2_3": [(331, 2467)],
    "Set3_1": [(1136, 8352)],
    "Set3_2": [(333, 5871)],
    "Set3_3": [(596, 9566)],
    "Set4_1": [(953, 6294)],
    "Set4_2": [(851, 3851)],
    "Set4_3": [(241, 3241)],
    "Set5_1": [(686, 1172), (1772, 2253)],
    "Set5_2": [(1633, 2955), (7031, 7553), (8057, 10608)],
    "Set6_1": [(1723, 2800)],
    "Set6_2": [(1037, 4830)],
}

SET_TO_CASE: Dict[str, int] = {
    "Set1_1": 1,
    "Set1_2": 1,
    "Set1_3": 1,
    "Set2_1": 2,
    "Set2_2": 2,
    "Set2_3": 2,
    "Set3_1": 3,
    "Set3_2": 3,
    "Set3_3": 3,
    "Set4_1": 4,
    "Set4_2": 4,
    "Set4_3": 4,
    "Set5_1": 5,
    "Set5_2": 5,
    "Set6_1": 6,
    "Set6_2": 6,
}

ALL_FAULT_SETS = sorted(SET_TO_CASE.keys())

TRAIN_SETS = list(ALL_FAULT_SETS)
TEST_SETS = list(ALL_FAULT_SETS)

TRAIN_NORMAL_KEYS = ("T1", "T2", "T3")

DEFAULT_TRAIN_RATIO = 970 / (970 + 2024)
DEFAULT_SPLIT_SEED = 2023

DEFAULT_WINDOW_SIZE = 50
DEFAULT_STRIDE = 50

DEFAULT_N_VARS = 23
MAX_N_VARS = 24
