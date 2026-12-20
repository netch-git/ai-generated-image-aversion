"""Smoke tests for the paper-template repository layout and core files."""

from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parent.parent


class TestRepositorySmoke(unittest.TestCase):
    def test_required_directories_exist(self) -> None:
        required_dirs = [
            "config",
            "protocol",
            "literature",
            "literature/pdfs",
            "data/raw",
            "data/processed",
            "src",
            "scripts",
            "tests",
            "audited_outputs/figures",
            "audited_outputs/tables",
            "manuscript",
        ]
        for rel_path in required_dirs:
            with self.subTest(directory=rel_path):
                self.assertTrue((REPO_ROOT / rel_path).is_dir(), f"Missing directory: {rel_path}")

    def test_required_root_files_exist(self) -> None:
        required_files = [
            "README.md",
            "GEMINI.md",
            ".gitignore",
            "CITATION.cff",
            "LICENSE",
            "requirements.txt",
            "manuscript/_quarto.yml",
            "manuscript/manuscript.qmd",
        ]
        for rel_path in required_files:
            with self.subTest(file=rel_path):
                self.assertTrue((REPO_ROOT / rel_path).is_file(), f"Missing file: {rel_path}")

    def test_gemini_md_un_ekap_url(self) -> None:
        text = (REPO_ROOT / "GEMINI.md").read_text(encoding="utf-8")
        self.assertIn("https://ekap.desa.un.org/", text)
        self.assertNotIn("`https://un.org`", text)

    def test_citation_cff_metadata(self) -> None:
        text = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertIn("Yamane", text)
        self.assertIn("Koichi", text)
        self.assertIn("0009-0007-8227-5727", text)

    def test_license_is_mit(self) -> None:
        text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("MIT License", text)
        self.assertIn("Koichi Yamane", text)

    def test_gitignore_excludes_data_and_pdfs(self) -> None:
        text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("data/raw/*", text)
        self.assertIn("data/processed/*", text)
        self.assertIn("literature/pdfs/*", text)

    def test_quarto_config_formats(self) -> None:
        text = (REPO_ROOT / "manuscript/_quarto.yml").read_text(encoding="utf-8")
        self.assertIn("docx:", text)
        self.assertIn("pdf:", text)
        self.assertIn("keep-tex: true", text)


if __name__ == "__main__":
    unittest.main()
