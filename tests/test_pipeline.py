"""Unit tests for the AI-generated image aversion research pipeline and governance scripts."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


class TestPipelineComponents(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.utils = _load_module("utils", "src/utils.py")
        cls.study3 = _load_module("study3", "src/02_study3_richhf_bottomup.py")
        cls.study1 = _load_module("study1", "src/04_study1_meta_masem.py")
        cls.audit = _load_module("audit", "scripts/audit_manuscript.py")
        cls.apply_meta = _load_module("apply_meta", "scripts/apply_metadata.py")
        cls.verify_ref = _load_module("verify_ref", "scripts/verify_references.py")

    def test_load_config_has_target_journal_and_anchors(self) -> None:
        cfg = self.utils.load_config()
        self.assertEqual(cfg["target_journal"]["name"], "Computers in Human Behavior")
        self.assertEqual(cfg["target_journal"]["abstract_max_words"], 250)
        self.assertGreaterEqual(len(cfg["anchor_dois"]), 5)

    def test_shapley_lmg_sums_to_total_r2(self) -> None:
        rng = np.random.default_rng(42)
        n = 300
        X = rng.normal(size=(n, 3))
        # Induce predictor correlation
        X[:, 1] = 0.5 * X[:, 0] + rng.normal(scale=0.8, size=n)
        y = 0.6 * X[:, 0] + 0.4 * X[:, 1] + 0.25 * X[:, 2] + rng.normal(scale=0.5, size=n)
        names = ["aesthetics_score", "artifact_score", "misalignment_score"]

        sh = self.study3.compute_shapley_lmg(X, y, names)
        full_r2 = self.study3._ols_r2(X, y)
        self.assertAlmostEqual(sum(sh.values()), full_r2, places=10)
        for v in sh.values():
            self.assertGreater(v, 0.0)

    def test_classify_prompt_category(self) -> None:
        cfg = self.utils.load_config()
        pats = cfg["prompt_categories"]
        self.assertEqual(self.study3.classify_prompt_category("an oil painting of a sunset", pats), "art_illustration")
        self.assertEqual(self.study3.classify_prompt_category("a close up portrait of a woman", pats), "portrait_human")
        self.assertEqual(self.study3.classify_prompt_category("a realistic product photo", pats), "photorealistic_commercial")
        self.assertEqual(self.study3.classify_prompt_category("a red square on white", pats), "other")

    def test_reml_meta_analysis_egger_and_loo(self) -> None:
        yi = np.array([-0.50, -0.35, -0.60, -0.20, -0.45])
        vi = np.array([0.04, 0.05, 0.03, 0.06, 0.04])
        res = self.study1.reml_meta_analysis(yi, vi)
        self.assertLess(res["estimate"], 0.0)
        self.assertLess(res["ci_low"], res["estimate"])
        self.assertGreater(res["ci_high"], res["estimate"])
        self.assertGreaterEqual(res["tau2"], 0.0)

        eg = self.study1.egger_regression_test(yi, vi)
        self.assertTrue(np.isfinite(eg["intercept"]))
        self.assertTrue(0.0 <= eg["p_value"] <= 1.0)

        loo = self.study1.leave_one_out(yi, vi, ["s1", "s2", "s3", "s4", "s5"])
        self.assertEqual(len(loo), 5)

    def test_tssem_parallel_mediation_python(self) -> None:
        rows = [
            ("label", "effort", -0.45, 500),
            ("label", "creativity", -0.40, 500),
            ("label", "narrativity", -0.30, 500),
            ("label", "eval", -0.35, 500),
            ("effort", "creativity", 0.35, 500),
            ("effort", "narrativity", 0.25, 500),
            ("creativity", "narrativity", 0.30, 500),
            ("effort", "eval", 0.40, 500),
            ("creativity", "eval", 0.35, 500),
            ("narrativity", "eval", 0.20, 500),
        ]
        cdf = pd.DataFrame(rows, columns=["var1", "var2", "r", "n"])
        pooled, med = self.study1.tssem_parallel_mediation_python(cdf, n_boot=100, seed=42)
        self.assertEqual(len(pooled), 10)
        self.assertEqual(len(med), 5)
        ind_eff = float(med.loc[med["pathway"] == "indirect_effort", "estimate"].iloc[0])
        self.assertLess(ind_eff, 0.0)

    def test_audit_manuscript_flags_issues_and_passes_clean(self) -> None:
        dirty = "---\ntitle: T\nabstract: TODO delve groundbreaking\n---\n\nThis is a tapestry."
        errs = self.audit.audit_text(dirty, abstract_max_words=250, blind=True, sensitive_tokens=["Koichi Yamane"])
        self.assertGreaterEqual(len(errs), 3)

        clean = "---\ntitle: T\nabstract: Concise factual summary of findings.\n---\n\n# Intro\n\nObjective text."
        self.assertEqual(
            self.audit.audit_text(clean, abstract_max_words=250, blind=True, sensitive_tokens=["Koichi Yamane"]),
            [],
        )

        leaked = "---\ntitle: T\nabstract: Clean summary.\n---\n\nWritten by Koichi Yamane."
        leak_errs = self.audit.audit_text(leaked, abstract_max_words=250, blind=True, sensitive_tokens=["Koichi Yamane"])
        self.assertTrue(any("Double-blind leak" in e for e in leak_errs))

        low_copula_abs = " ".join(["Models evaluate visual stimuli across cohorts without copulas."] * 14)
        low_cop_qmd = f"---\ntitle: T\nabstract: {low_copula_abs}\n---\n\n# Intro\n\nCrucially, results differ."
        low_errs = self.audit.audit_text(low_cop_qmd, abstract_max_words=250, blind=False)
        self.assertTrue(any("Gen-1 AI marker" in e and "crucially" in e for e in low_errs))
        self.assertTrue(any("copula density" in e for e in low_errs))

    def test_apply_metadata_toggles_blind_and_preprint(self) -> None:
        sample = "---\ntitle: Study\nsubtitle: Draft\nauthor:\n  - name: X\n    affiliation: Y\n---\n\n# Body\n"
        blind_profile = {
            "subtitle": "Anonymized",
            "authors": [{"name": "Anonymous Author(s)", "affiliation": "[Removed]", "orcid": ""}],
        }
        preprint_profile = {
            "subtitle": "Preprint",
            "authors": [{"name": "Koichi Yamane", "affiliation": "Independent Researcher, Japan", "orcid": "0009-0007-8227-5727"}],
        }
        out_blind = self.apply_meta.apply_metadata_to_qmd(sample, blind_profile)
        self.assertIn("Anonymous Author(s)", out_blind)
        self.assertNotIn("Koichi Yamane", out_blind)

        out_pre = self.apply_meta.apply_metadata_to_qmd(out_blind, preprint_profile)
        self.assertIn("Koichi Yamane", out_pre)
        self.assertIn("0009-0007-8227-5727", out_pre)

    def test_verify_references_parser(self) -> None:
        bib = '@article{bell2023,\n  title = {Humans versus AI},\n  doi = {10.1186/s41235-023-00499-6},\n}\n'
        entries = self.verify_ref.parse_bibtex_entries(bib)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["doi"], "10.1186/s41235-023-00499-6")

    def test_harmonize_bellaiche_study2_and_h2_asymmetry(self) -> None:
        study2 = _load_module("study2", "src/03_study2_ipd_reanalysis.py")
        rng = np.random.default_rng(42)
        rows = []
        for pid in range(1, 21):
            for s in range(1, 7):
                ai = 1 if s % 2 == 0 else 0
                rows.append(
                    {
                        "ResponseId": pid,
                        "ImageNum": s,
                        "Mancheck": "AI" if ai else "Human",
                        "paintType": "R" if s <= 3 else "A",
                        "like": 4 - 0.3 * ai + rng.normal(0, 0.5),
                        "beauty": 4 - 0.3 * ai + rng.normal(0, 0.5),
                        "profound": 4 - 0.9 * ai + rng.normal(0, 0.5),
                        "worth": 4 - 1.0 * ai + rng.normal(0, 0.5),
                        "meaningful": 4 - 0.8 * ai + rng.normal(0, 0.5),
                        "effort": 4 - 1.1 * ai + rng.normal(0, 0.5),
                        "story": 3.5 - 0.5 * ai + rng.normal(0, 0.5),
                        "emo": 3.5 - 0.4 * ai + rng.normal(0, 0.5),
                    }
                )
        raw = pd.DataFrame(rows)
        harm = study2.harmonize_bellaiche_study2(raw)
        self.assertIn("ai_label", harm.columns)
        self.assertIn("sensory_index", harm.columns)
        self.assertIn("meaning_worth_index", harm.columns)
        h2 = study2.fit_h2_domain_asymmetry(harm)
        self.assertFalse(h2.empty)
        inter = float(h2.loc[h2["term"] == "ai_label:is_meaning_worth", "estimate"].iloc[0])
        self.assertLess(inter, 0.0)


if __name__ == "__main__":
    unittest.main()
