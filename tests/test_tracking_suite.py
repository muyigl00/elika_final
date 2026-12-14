from pathlib import Path
import sys

import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from intercept_sim import load_intercept_config
from tracking_suite import case_config, load_suite


def test_tracking_suite_has_seven_active_isolated_cases():
    base_path, timeout, cases = load_suite(ROOT / "configs/tracking_suite.yaml")
    assert base_path == (ROOT / "configs/intercept.yaml").resolve()
    assert timeout == 900.0
    assert len(cases) == 7
    assert len({case["id"] for case in cases}) == 7
    assert min(float(case["target_speed_kmh"]) for case in cases) == 300.0
    assert max(float(case["target_speed_kmh"]) for case in cases) == 600.0


def test_tracking_suite_enables_active_interception():
    base = yaml.safe_load((ROOT / "configs/intercept.yaml").read_text())
    _, _, cases = load_suite(ROOT / "configs/tracking_suite.yaml")
    for index, case in enumerate(cases, 1):
        config = case_config(base, case, index)
        assert config["intercept"]["evaluation_only"] is False
        assert config["intercept"]["pursuer_max_speed_kmh"] > config["intercept"][
            "target_speed_kmh"
        ]
        assert 0.0 < config["intercept"]["closest_approach_m"] < config["intercept"][
            "radar_radius_m"
        ]


def test_extreme_suite_has_coordinated_curves_and_rear_chases(tmp_path):
    base = yaml.safe_load((ROOT / "configs/intercept.yaml").read_text())
    _, _, cases = load_suite(ROOT / "configs/tracking_suite_extreme.yaml")
    assert len(cases) == 7
    assert sum(case.get("intercept", {}).get("launch_trigger") == "after_target_x"
               for case in cases) == 2
    assert sum(bool(case.get("flight_path", {}).get("segments")) for case in cases) == 6
    assert any(
        abs(segment["bank_deg"]) == 35
        for case in cases
        for segment in case.get("flight_path", {}).get("segments", [])
    )
    for index, case in enumerate(cases, 1):
        generated = tmp_path / f"case_{index}.yaml"
        generated.write_text(yaml.safe_dump(case_config(base, case, index)))
        validated = load_intercept_config(generated)
        assert validated["target_flight_path"]["mode"] == "coordinated_turns"
