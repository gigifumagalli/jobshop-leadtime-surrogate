"""The generator is the source of truth: regenerating the model must reproduce the committed .alp exactly.

If this fails, either the generator changed without regenerating (run `python3 simulation/model/build_alp.py` and commit
both), or the .alp was edited and saved in the AnyLogic editor (port the change into build_alp.py, then regenerate).
"""

import hashlib
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "simulation" / "model" / "build_alp.py"
COMMITTED = ROOT / "simulation" / "model" / "JobShop" / "JobShop.alp"


def _load_generator():
    spec = importlib.util.spec_from_file_location("build_alp", GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_regenerated_model_matches_committed_alp():
    regenerated = _load_generator().build()
    assert _sha256(regenerated) == _sha256(COMMITTED.read_text(encoding="utf-8"))


def test_generator_is_deterministic_within_one_process():
    gen = _load_generator()
    assert gen.build() == gen.build()  # IDs restart on every build
