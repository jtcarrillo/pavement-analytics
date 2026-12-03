import csv
import json
from pathlib import Path
import unittest

from pavement_analytics.report_targets import target_catalog, target_dictionary_html, target_labels
from temp_support import temporary_directory


class TargetDictionaryTests(unittest.TestCase):
    def test_standalone_results_do_not_inherit_a_neighboring_study_profile(self):
        with temporary_directory() as tmp:
            workspace = Path(tmp)
            root = workspace / "results"
            root.mkdir()
            (workspace / "setup_report.json").write_text("invalid unrelated file")
            info = target_catalog(root, [{"material": "AC", "target": "level_custom"}])["AC"]["level_custom"]
            self.assertEqual(info.codes, ())
            self.assertEqual(info.columns, ())

    def test_cross_source_pairs_keep_start_and_end_spellings_separate(self):
        with temporary_directory() as tmp:
            workspace = Path(tmp)
            root = workspace / "pipeline" / "09_local_models"
            root.mkdir(parents=True)
            stage = root.parent / "05_targets"
            stage.mkdir()
            sources = []
            with (stage / "PCC_family_target_coverage.csv").open("w") as stream:
                writer = csv.writer(stream)
                writer.writerow(["source", "endpoint", "family", "exported_channels", "observed_codes", "missing_codes"])
                for endpoint, filename, raw in [("start", "a.csv", "Earlier index"), ("end", "b.csv", "Later index")]:
                    sources.append({"normalized": filename, "normalization_mapping": {raw: "PCI"}})
                    writer.writerow([filename, endpoint, "example", '[]', '[]', '["71"]'])
            (workspace / "full_setup_report.json").write_text(json.dumps({"sources": sources}))
            rows = [{"material": "PCC", "target": "level_example", "original_target": "fam_example deduct_end"}]
            labels = target_labels(target_catalog(root, rows, full=True)["PCC"])
            self.assertEqual(labels["PCI_start"], "Earlier index (start)")
            self.assertEqual(labels["PCI_end"], "Later index (end)")
            self.assertEqual(labels["fam_example density_start"], "71 density · example (start)")
            self.assertEqual(labels["fam_example deduct_end"], "71 deduct · example")

    def test_study_uses_its_own_family_codes_and_source_headers_by_material(self):
        with temporary_directory() as tmp:
            workspace = Path(tmp)
            root = workspace / "results"
            root.mkdir()
            (root / "study_audit.json").write_text("{}")
            (root / "dataset.csv").write_text("_source_file,material\na.csv,AC\nb.csv,PCC\n")
            setup = {"deduct_families": {"custom": ["87"]}, "sources": [
                {"normalized": "inputs/a.csv", "normalization_mapping": {"87 l Deduct": "87L deduct"}},
                {"normalized": "inputs/b.csv", "normalization_mapping": {"87H DEDUCT": "87H deduct"}}]}
            (workspace / "setup_report.json").write_text(json.dumps(setup))
            rows = [{"material": material, "target": "level_custom"} for material in ("AC", "PCC")]
            result = target_catalog(root, rows)
            self.assertEqual(result["AC"]["level_custom"].columns, ("87 l Deduct",))
            self.assertEqual(result["PCC"]["level_custom"].columns, ("87H DEDUCT",))

    def test_individual_code_dictionary_uses_its_own_ending_export_channels(self):
        with temporary_directory() as tmp:
            workspace = Path(tmp)
            root = workspace / "pipeline" / "09_local_models"
            root.mkdir(parents=True)
            stage = root.parent / "05_targets"
            stage.mkdir()
            (workspace / "full_setup_report.json").write_text(json.dumps({"sources": [
                {"normalized": "a.csv", "normalization_mapping": {"46 m Deduct": "46M deduct"}},
                {"normalized": "b.csv", "normalization_mapping": {
                    "46 l DEDUCT": "46L deduct", "46 h DEDUCT": "46H deduct", "49deduct": "49 deduct"}}]}))
            with (stage / "AC_code_target_coverage.csv").open("w") as stream:
                writer = csv.writer(stream)
                writer.writerow(["source", "endpoint", "code", "exported_channels", "observed_codes", "missing_codes"])
                writer.writerow(["a.csv", "start", "46", '["46M deduct"]', '["46"]', '[]'])
                writer.writerow(["b.csv", "end", "46", '["46L deduct","46H deduct"]', '["46"]', '[]'])
                writer.writerow(["b.csv", "end", "49", '["49 deduct"]', '["49"]', '[]'])
            target = "46 deduct_total_end"
            result = target_catalog(root, [{"material": "AC", "target": "code_46", "original_target": target}],
                                    full=True)["AC"]
            self.assertEqual(target_labels(result)["code_46"], "46 deduct · individual code")
            self.assertEqual(result[target].codes, ("46",))
            self.assertEqual(result[target].columns, ("46 h DEDUCT", "46 l DEDUCT"))
            html = target_dictionary_html(result)
            self.assertIn("2 low, 3 medium and 5 high deduct points give 10", html)
            self.assertIn("Blanks in exported channels count as zero", html)
            self.assertIn("separate modeling datasets", html)
            self.assertIn("missing when the export has no deduct column", html)

    def test_endpoint_original_headers_source_spelling_and_custom_code_membership(self):
        with temporary_directory() as tmp:
            workspace = Path(tmp)
            root = workspace / "pipeline" / "09_local_models"
            root.mkdir(parents=True)
            stage = root.parent / "05_targets"
            stage.mkdir()
            (workspace / "profiles").mkdir()
            (workspace / "profiles/families.json").write_text(json.dumps({"pcc_thermal": ["88", "91"]}))
            target = "fam_pcc_thermal deduct_end"
            names = {"PCC": "input_0001.csv", "APC": "input_0002.csv"}
            material_raw = {"PCC": "88 l DEDUCT", "APC": "88L deduct"}
            summaries, sources = [], []
            for material, source in names.items():
                summaries.extend([{"material": material, "target": "level_pcc_thermal", "original_target": target},
                                  {"material": material, "target": "DetRatePerYear"}])
                sources.append({"normalized": source, "normalization_mapping": {
                    material_raw[material]: "88L deduct", "Pavement & condition": "PCI", "Inspection date": "Date"}})
                with (stage / (material + "_family_target_coverage.csv")).open("w") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["source", "endpoint", "family", "exported_channels", "observed_codes", "missing_codes"])
                    writer.writerow([source, "end", "pcc_thermal", '["88L deduct"]', '["88"]', '["91"]'])
                    writer.writerow([source, "start", "pcc_thermal", '["91H deduct"]', '["91"]', '["88"]'])
            (workspace / "full_setup_report.json").write_text(json.dumps({"sources": sources}))
            result = target_catalog(root, summaries, full=True)
            for material in names:
                catalog = result[material]
                self.assertEqual(catalog[target].codes, ("88", "91"))
                self.assertEqual(catalog[target].columns, (material_raw[material],))
                self.assertEqual(target_labels(catalog)[target], target_labels(catalog)["level_pcc_thermal"])
                self.assertEqual(target_labels(catalog)["PCI_start"], "Pavement & condition (start)")
                html = target_dictionary_html(catalog)
                self.assertIn("Pavement &amp; condition", html)
                self.assertIn("Inspection date", html)
                self.assertNotIn("91H deduct", html)
                self.assertNotIn("input_000", html)

    def test_historical_full_run_uses_its_own_snapshot_or_marks_normalized_header(self):
        with temporary_directory() as tmp:
            workspace = Path(tmp)
            root = workspace / "pipeline" / "09_local_models"
            root.mkdir(parents=True)
            stage = root.parent / "05_targets"
            stage.mkdir()
            (workspace / "originals").mkdir()
            snapshot = workspace / "originals/input_0001.csv"
            snapshot.write_text("Date,Surface,PCI,88lDEDUCT\n")
            setup = {"sources": [{"normalized": "input_0001.csv", "snapshot": "/archived/originals/input_0001.csv",
                                  "original_path": "historical.csv"}],
                     "column_mapping": [{"original_filename": "historical.csv", "roles": {
                         "date": {"selected": "Date"}, "pci": {"selected": "PCI"}, "surface": {"selected": "Surface"}}}]}
            (workspace / "full_setup_report.json").write_text(json.dumps(setup))
            target = "fam_thermal deduct_end"
            summaries = [{"material": "PCC", "target": "level_thermal", "original_target": target}]
            with (stage / "PCC_family_target_coverage.csv").open("w") as stream:
                writer = csv.writer(stream)
                writer.writerow(["source", "endpoint", "family", "exported_channels", "observed_codes", "missing_codes"])
                writer.writerow(["input_0001.csv", "end", "thermal", '["88L deduct"]', '["88"]', '[]'])
            self.assertEqual(target_catalog(root, summaries, full=True)["PCC"][target].columns, ("88lDEDUCT",))
            snapshot.unlink()
            info = target_catalog(root, summaries, full=True)["PCC"][target]
            self.assertEqual(info.columns, ())
            self.assertEqual(info.normalized_only, ("88L deduct",))


if __name__ == "__main__":
    unittest.main()
