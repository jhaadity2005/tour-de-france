"""Comprehensive Peloton test suite: leakage, official/original, VAM, lineage, Python-JS fuzzy parity, API & manifest."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ml"))

from backend.main import app
from backend.model_runtime.loader import PelotonModelRuntime
from peloton_ml.features import assert_no_edition_leakage, build_chronological_features, edition_based_split
from peloton_ml.fuzzy import PelotonFuzzyEngine, default_peloton_fuzzy_params
from pipeline.identity import RiderIdentityResolver, resolve_team_lineage
from pipeline.normalize import compute_vam, format_race_time, format_time_gap
from pipeline.simulator import generate_simulated_peloton_dataset


class TestPelotonPlatform(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_vam_and_time_formatters(self) -> None:
        # 1200m climbed in 45 min (2700s) -> 1600.0 m/h
        self.assertAlmostEqual(compute_vam(1200.0, 2700.0), 1600.0, places=1)
        self.assertEqual(format_race_time(3665), "1:01:05")
        self.assertEqual(format_time_gap(125), "+2:05")
        self.assertEqual(format_time_gap(0), "0:00")

    def test_team_lineage_and_rider_identity(self) -> None:
        self.assertEqual(resolve_team_lineage("Team Sky"), resolve_team_lineage("INEOS Grenadiers"))
        self.assertEqual(resolve_team_lineage("Rabobank"), resolve_team_lineage("Team Visma-Lease a Bike"))
        res = RiderIdentityResolver()
        r1 = res.resolve("Primož Roglič")
        r2 = res.resolve("Primoz Roglic")
        self.assertEqual(r1, r2)

    def test_official_vs_original_and_war_gaps(self) -> None:
        # 1915-1918 and 1940-1946 must not exist
        self.assertEqual(self.client.get("/api/editions/1916").status_code, 404)
        self.assertEqual(self.client.get("/api/editions/1943").status_code, 404)
        # 2003 officially vacated, original preserved
        off = self.client.get("/api/editions/2003?classification=official").json()
        orig = self.client.get("/api/editions/2003?classification=original").json()
        self.assertTrue(off["edition"]["result_amended"])
        self.assertIn("vacated", off["edition"]["winner_official_name"].lower())
        self.assertNotEqual(off["edition"]["winner_official_name"], orig["edition"]["winner_original_name"])

    def test_chronological_edition_split_zero_leakage(self) -> None:
        tables = generate_simulated_peloton_dataset(seed=11, n_riders=60, stages_per_edition_modern=4)
        feat = build_chronological_features(tables["editions"], tables["stages"], tables["stage_results"], tables["gc_standings"], tables["riders"])
        tr, va, te, f26 = edition_based_split(feat)
        assert_no_edition_leakage(tr, va, te, f26)
        self.assertLess(int(tr["year"].max()), int(va["year"].min()))
        self.assertLess(int(va["year"].max()), int(te["year"].min()))

    def test_python_vs_js_dual_fuzzy_parity(self) -> None:
        params = default_peloton_fuzzy_params()
        fis = PelotonFuzzyEngine(params)
        sd_case = {"distance_km": 202, "elevation_gain_m": 4450, "steepest_grad": 9.4, "climbs_last_30km": 2, "race_fatigue": 17, "weather": 42}
        rt_case = {"mountain": 89, "tt": 81, "sprint": 40, "puncheur": 76, "consistency": 86}

        js_src = (ROOT / "frontend" / "js" / "fuzzy_engine.js").read_text(encoding="utf-8").replace("export function ", "function ")
        js_code = js_src + f"""
const p = {json.dumps(params)};
console.log(JSON.stringify({{
  sd: evaluateStageDifficultyJS(p, {json.dumps(sd_case)}),
  rt: evaluateRiderTypeJS(p, {json.dumps(rt_case)})
}}));
"""
        out = json.loads(subprocess.run(["node", "-e", js_code], capture_output=True, text=True, check=True).stdout)
        py_sd = fis.evaluate_stage_difficulty(sd_case)
        py_rt = fis.evaluate_rider_type(rt_case)
        self.assertAlmostEqual(py_sd["score"], out["sd"]["score"], places=3)
        self.assertEqual(py_sd["difficulty_class"], out["sd"]["difficulty_class"])
        self.assertEqual(py_rt["primary_type"], out["rt"]["primary_type"])

    def test_api_endpoints_and_manifest_fallback(self) -> None:
        self.assertEqual(self.client.get("/api/health").json()["status"], "ok")
        ov = self.client.get("/api/overview").json()
        self.assertEqual(ov["hero_stats"]["editions"], 113)
        self.assertIn("2026 edition:", ov["status_2026"])

        pred = self.client.post("/api/predict", json={"year": 2025, "stage_number": 12, "mode": "gc"}).json()["prediction"]
        self.assertIn("not betting", pred["disclaimer"].lower())
        self.assertGreater(len(pred["contenders"]), 0)

        with tempfile.TemporaryDirectory() as tmp:
            rt = PelotonModelRuntime(artifacts_dir=Path(tmp))
            self.assertFalse(rt.ready)
            fb = rt.predict_contenders([{"rider_id": "r1", "name": "Test", "pre_gc_rank": 1}], {"stage_number": 10})
            self.assertEqual(fb["status"], "fallback_persistence")


if __name__ == "__main__":
    unittest.main()
