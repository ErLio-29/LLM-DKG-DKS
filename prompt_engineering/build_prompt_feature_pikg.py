from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_prompt_readable import run_build

if __name__ == "__main__":
    run_build("prompt_feature_pikg")
