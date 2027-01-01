"""The investment study's model is generated from part 1's: same flow, same defaults, and always the same file."""

import importlib.util
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "investment_study" / "model"


def _load_generator():
    spec = importlib.util.spec_from_file_location("build_alp_investment", MODEL_DIR / "build_alp_investment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_regenerated_model_matches_committed_alp():
    gen = _load_generator()
    assert gen.build() == gen.build()  # IDs restart on every build
    assert gen.build() == gen.OUT.read_text(encoding="utf-8")


def test_model_file_is_complete():
    gen = _load_generator()
    text = gen.build()
    root = ET.fromstring(text.encode("utf-8"))  # valid XML
    assert "@" not in "".join(root.find("Model/Name").itertext()) and "@ID" not in text  # no template gaps left
    ids = [e.text for e in root.iter("Id")]
    assert len(ids) == len(set(ids))
    experiment = root.find("Model/Experiments/ReinforcementLearningExperiment")
    assert [f.findtext("Name") for f in experiment.findall("ConfigurationField")] == [n for n, *_ in gen.INPUTS]
    assert [f.findtext("Name") for f in experiment.findall("ObservationField")] == [n for n, *_ in gen.OBS]


def test_defaults_are_the_shop_of_part_1():
    gen = _load_generator()
    defaults = {n: d for n, _, d, *_ in gen.INPUTS}
    assert all(defaults[n] == d for n, _, d, *_ in gen.g.INPUTS)
    assert {n: float(d) for n, d in defaults.items() if n not in {i[0] for i in gen.g.INPUTS}} == {
        "n_machines": 2, "n_testbays": 1, "n_bays": 4, "n_testers": 0, "test_first": 0, "small_may_pass": 0,
        "machining_factor": 1, "assembly_factor": 1, "test_factor": 1}
    assert [b[:2] for b in gen.FLOW] == [b[:2] for b in gen.g.FLOW]  # an extra block would change the runs (BUG_LOG B18)


def test_a_copy_of_the_previous_run_is_run_again(monkeypatch):
    """BUG_LOG B20: rarely the model answers with the orders of the run before."""
    import sys
    from types import SimpleNamespace

    import pytest

    pytest.importorskip("alpyne")
    sys.path.insert(0, str(ROOT / "scripts"))
    import investment_model as m

    def run(shops, answers):
        answers, sim = iter(answers), SimpleNamespace(engine_settings=SimpleNamespace(seed=0))
        monkeypatch.setattr(m.run_batch, "_sim", lambda: sim)
        monkeypatch.setattr(m.run_batch, "_reset_and_wait", lambda *a: (SimpleNamespace(observation={"arrival_h": next(answers)}), 1))
        m._LAST.clear()
        return [list(m._run(shop, list(m.TYPES), {})["arrival_h"]) for shop in shops]

    a, b = [1.0, 2.0], [1.5, 2.5]
    assert run([{"seed": 1}, {"seed": 2}], [a, a, b]) == [a, b]  # the second answer is the first one again
    assert run([{"seed": 1}, {"seed": 1, "demand_per_day": 4.0}], [a, a, b]) == [a, b]  # also with the same seed
    assert run([{"seed": 1}, {"seed": 1, "n_bays": 5}], [a, a, a]) == [a, a]  # the same twice: really the same arrivals
    assert run([{"seed": 1}], [[], a]) == [a]  # a run without orders is repeated (BUG_LOG B8)
    with pytest.raises(RuntimeError):
        run([{"seed": 1}, {"seed": 2}], [a, a, a, a])
