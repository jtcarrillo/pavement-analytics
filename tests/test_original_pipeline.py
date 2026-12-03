"""Regression coverage for source-specific targets and model feature boundaries."""
import contextlib
import io
import json
from pathlib import Path
import unittest

import pandas as pd

from pavement_analytics.original.common import Run, read_table, write_csv
from pavement_analytics.original.pipeline import DEFAULTS, Pipeline
from temp_support import temporary_directory


class OriginalPipelineRegressionTests(unittest.TestCase):
    def setUp(self):
        temporary = temporary_directory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.raw = self.root / "raw"
        self.raw.mkdir()

    def pipeline(self, files=(), **changes):
        config = {**DEFAULTS, "output_dir": str(self.root / "run"),
                  "surfaces": ["PCC"], "skip_climate": True,
                  "min_groups": 1, **changes}
        return Pipeline(config, Run(config["output_dir"], "generated-fixture", config, []), list(files), {})

    @staticmethod
    def quiet(function, *args):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return function(*args)

    def test_unexported_family_is_missing_while_exported_zero_remains_observed(self):
        exports = {
            "freeze.csv": {"64L deduct": [1, 3], "64M deduct": [0, 2]},
            "load.csv": {"62L deduct": [2, 4]},
            "zero.csv": {"64L deduct": [0, 0], "69L deduct": [0, 0]},
            "quantity_only.csv": {"64L (Slabs)": [1, 2]},
        }
        files = []
        for name, measurements in exports.items():
            frame = pd.DataFrame({"SectionUniqueID": ["001", "001"],
                                  "Date": ["2019-01-01", "2020-01-01"], "PCI": [100, 90],
                                  "Inspected Surface Type": ["PCC", "PCC"],
                                  "IsConstruction": [False, False], **measurements})
            path = self.raw / name
            frame.to_csv(path, index=False)
            files.append(path)
        pipeline = self.pipeline(files)
        self.quiet(pipeline.ingest)
        inspections = read_table(pipeline.path("01_split", "PCC"))
        for name, measurements in exports.items():
            expected = sorted(c for c in measurements if c.endswith(" deduct"))
            for schema in inspections.loc[inspections._source_file.eq(name), "_pipeline_deduct_schema"]:
                self.assertEqual(json.loads(schema), expected)
        self.quiet(pipeline.pair, "PCC")
        paired = read_table(pipeline.path("02_pairs", "PCC"))
        for when in ("start", "end"):
            for row in paired.to_dict("records"):
                name = row[f"_source_file_{when}"]
                self.assertEqual(json.loads(row[f"_pipeline_deduct_schema_{when}"]),
                                 sorted(c for c in exports[name] if c.endswith(" deduct")))
        self.quiet(pipeline.location_rate, "PCC")
        self.quiet(pipeline.climate, "PCC")
        self.quiet(pipeline.derive_targets, "PCC")
        targets = read_table(pipeline.path("05_targets", "PCC")).set_index("_source_file_end")
        freeze = "fam_pcc_freeze_thaw deduct_end"
        load = "fam_pcc_load deduct_end"
        self.assertEqual(targets.loc["freeze.csv", freeze], 5)
        self.assertEqual(targets.loc["zero.csv", freeze], 0)
        self.assertTrue(targets.loc[["load.csv", "quantity_only.csv"], freeze].isna().all())
        self.assertEqual(targets.loc["load.csv", load], 4)
        self.assertTrue(targets.loc[["freeze.csv", "zero.csv", "quantity_only.csv"], load].isna().all())
        moisture = "fam_pcc_moisture deduct_end"
        self.assertEqual(targets.loc["zero.csv", moisture], 0)
        self.assertTrue(targets.loc[["freeze.csv", "load.csv", "quantity_only.csv"], moisture].isna().all())
        schema_audit = pd.read_csv(pipeline.out / "01_split/source_family_schema.csv").set_index(["source", "family"])
        partial = schema_audit.loc[("freeze.csv", "pcc_freeze_thaw")]
        self.assertEqual(partial.coverage, "partial")
        self.assertEqual(json.loads(partial.observed_codes), ["64"])
        self.assertEqual(json.loads(partial.missing_codes), ["70", "74", "75"])
        self.assertEqual(schema_audit.loc[("quantity_only.csv", "pcc_freeze_thaw"), "coverage"], "unobserved")
        coverage = pd.read_csv(pipeline.out / "05_targets/PCC_family_target_coverage.csv").set_index(["source", "endpoint", "family"])
        absent = coverage.loc[("load.csv", "end", "pcc_freeze_thaw")]
        self.assertEqual(absent.coverage, "unobserved")
        self.assertEqual((absent.observed_rows, absent.unobserved_rows, absent.finite_target_rows), (0, 1, 0))
        partial = coverage.loc[("freeze.csv", "end", "pcc_freeze_thaw")]
        self.assertEqual(partial.coverage, "partial")
        self.assertEqual((partial.observed_rows, partial.finite_target_rows, partial.partial_family_rows), (1, 1, 1))
        zero = coverage.loc[("zero.csv", "end", "pcc_moisture")]
        self.assertEqual((zero.observed_rows, zero.unobserved_rows, zero.finite_target_rows), (1, 0, 1))

        # Isolate model preparation from numerical PCI checks: source availability
        # must survive target eligibility and must not become synthetic zero labels.
        curated = targets.reset_index()
        curated["export_gap_start"] = 0
        curated["export_gap_end"] = 0
        write_csv(pipeline.path("06_curated", "PCC"), curated)
        self.quiet(pipeline.modeling, "PCC")
        model = read_table(pipeline.path("07_modeling", "PCC")).set_index("partition_airfield")
        self.assertEqual(model.loc["zero.csv", freeze], 0)
        self.assertTrue(model.loc[["load.csv", "quantity_only.csv"], freeze].isna().all())
        self.assertEqual(model.loc["zero.csv", moisture], 0)
        self.assertTrue(model.loc[["freeze.csv", "load.csv", "quantity_only.csv"], moisture].isna().all())
        eligibility = pd.read_csv(pipeline.out / "07_modeling/PCC_target_eligibility.csv")
        freeze_eligibility = eligibility.loc[eligibility.target.eq(freeze)]
        self.assertEqual(freeze_eligibility.eligible.sum(), 2)
        self.assertEqual(freeze_eligibility.loc[~freeze_eligibility.eligible, "reason"].tolist(),
                         ["invalid_or_unobserved_target", "invalid_or_unobserved_target"])

    def test_individual_deducts_share_severities_and_keep_separate_model_inputs(self):
        surface = "AC_AAC_ACC"
        pipeline = self.pipeline(surfaces=[surface], dr_cv_reps=2, include_pci_rate=True, keep_distress=True)
        exports = {
            "graded": {"46L deduct": 2, "46M deduct": 3, "46H deduct": 4, "49L deduct": None},
            "bare": {"46 deduct": 7, "49L deduct": 1},
            "partial": {"49H deduct": 4, "55L (SqFt)": 9},
            "zero": {"46L deduct": None, "51H deduct": 0},
            "gap": {"46L deduct": 10},
            "ambiguous": {"46 deduct": 5, "46H deduct": 2},
        }
        rows = []
        for index, (source, channels) in enumerate(exports.items()):
            row = {"SectionUniqueID": str(index), "delta_days": 365 + index,
                   "PCI_start": 85 + index, "DetRatePerYear": -1 - index}
            for when in ("start", "end"):
                row["_source_file_" + when] = source
                row["_pipeline_deduct_schema_" + when] = json.dumps([c for c in channels if c.endswith(" deduct")])
                row.update({c + "_" + when: v for c, v in channels.items()})
            rows.append(row)
        write_csv(pipeline.path("04_climate", surface), pd.DataFrame(rows))
        stats, _ = self.quiet(pipeline.derive_targets, surface)
        self.assertEqual(stats["ambiguous_deduct_pairs"], 1)
        df = read_table(pipeline.path("05_targets", surface))
        targets = df.set_index("_source_file_end")
        individual = ["46 deduct_total_end", "49 deduct_total_end", "51 deduct_total_end"]
        family = "fam_ac_other deduct_end"
        self.assertNotIn("ambiguous", targets.index)
        self.assertEqual(targets.loc["graded", [*individual[:2], family]].tolist(), [9, 0, 9])
        self.assertEqual(targets.loc["bare", [*individual[:2], family]].tolist(), [7, 1, 8])
        self.assertTrue(pd.isna(targets.loc["partial", individual[0]]))
        self.assertEqual(targets.loc["partial", family], 4)
        self.assertEqual(targets.loc["zero", [individual[0], individual[2], family]].tolist(), [0, 0, 0])
        self.assertTrue(pd.isna(targets.loc["graded", individual[2]]))
        self.assertNotIn("55 deduct_total_end", targets)
        coverage = pd.read_csv(pipeline.out / "05_targets" / f"{surface}_code_target_coverage.csv", dtype={"code": str})
        audit = coverage.loc[coverage.endpoint.eq("end") & coverage.code.eq("46")].set_index("source")
        self.assertEqual(json.loads(audit.loc["graded", "exported_channels"]), ["46H deduct", "46L deduct", "46M deduct"])
        self.assertEqual(audit.loc["partial", "finite_target_rows"], 0)

        df["export_gap_start"] = 0
        df["export_gap_end"] = df._source_file_end.eq("gap").astype(int)
        write_csv(pipeline.path("06_curated", surface), df)
        stats, _ = self.quiet(pipeline.modeling, surface)
        self.assertEqual(stats["individual_targets"], individual)
        partition_stats, _ = self.quiet(pipeline.partitions)
        self.assertIn(individual[2], partition_stats["target_readiness"][surface])
        folder = pipeline.out / "07_modeling" / "partitioned"
        primary = read_table(folder / f"{surface}.csv")
        detail = read_table(folder / "individual" / f"{surface}.csv")
        self.assertFalse(set(individual) & set(primary))
        self.assertNotIn(family, detail)
        self.assertNotIn("DetRatePerYear", detail)
        self.assertFalse(any(c.startswith("fam_") and c.endswith("_end") for c in detail))
        gap = detail.partition_original_airfield.eq("gap")
        self.assertTrue(detail.loc[gap, individual].isna().all().all())
        self.assertFalse(primary.loc[gap, "DetRatePerYear"].isna().any())
        common_columns = primary.columns.intersection(detail.columns)
        pd.testing.assert_frame_equal(primary[common_columns], detail[common_columns])
        for source, labels in ((folder, pipeline.target_names(surface)), (folder / "individual", individual)):
            audit = read_table(source / f"{surface}_feature_audit.csv")
            self.assertEqual(set(audit.loc[audit.disposition.eq("TARGET"), "column"]), set(labels))
            features = audit.loc[audit.disposition.eq("KEEP"), "column"]
            self.assertIn("PCI_start", features.tolist())
            self.assertFalse(features.str.endswith(("_end", "_delta")).any())
            self.assertFalse(features.isin(["delta_days", "DetRatePerYear"]).any())

    def test_code_from_quarantined_endpoint_remains_an_unobserved_task(self):
        surface = "PCC"
        for only_invalid in (False, True):
            with self.subTest(only_invalid=only_invalid):
                pipeline = self.pipeline(output_dir=str(self.root / f"invalid_{only_invalid}"))
                # An end-only channel in a source distinct from its start source.
                rows = [{"_source_file_start": "initial", "_source_file_end": "bad_export",
                         "_pipeline_deduct_schema_start": "[]", "_pipeline_deduct_schema_end": '["64H deduct"]',
                         "64H deduct_end": "invalid", "PCI_start": 85, "SectionUniqueID": "1", "delta_days": 365}]
                if not only_invalid:
                    rows.append({"_source_file_start": "other", "_source_file_end": "other",
                                 "_pipeline_deduct_schema_start": "[]", "_pipeline_deduct_schema_end": '["70L deduct"]',
                                 "70L deduct_end": 4, "PCI_start": 90, "SectionUniqueID": "2", "delta_days": 500})
                write_csv(pipeline.path("04_climate", surface), pd.DataFrame(rows))
                self.quiet(pipeline.derive_targets, surface)
                df = read_table(pipeline.path("05_targets", surface))
                self.assertEqual(len(df), 0 if only_invalid else 1)
                self.assertTrue(df["64 deduct_total_end"].isna().all())
                self.assertNotIn("64 deduct_total_start", df)
                if not only_invalid:
                    self.assertEqual(df["70 deduct_total_end"].tolist(), [4])
                    self.assertEqual(df["fam_pcc_freeze_thaw deduct_end"].tolist(), [4])
                audit = pd.read_csv(pipeline.out / "05_targets" / "PCC_code_target_coverage.csv", dtype={"code": str})
                evidence = audit.loc[audit.source.eq("bad_export") & audit.code.eq("64")].iloc[0]
                self.assertEqual(json.loads(evidence.exported_channels), ["64H deduct"])
                self.assertEqual(evidence.rows, 0)
                self.assertEqual(evidence.finite_target_rows, 0)
                df["export_gap_start"], df["export_gap_end"] = 0, 0
                write_csv(pipeline.path("06_curated", surface), df)
                stats, _ = self.quiet(pipeline.modeling, surface)
                self.assertIn("64 deduct_total_end", stats["individual_targets"])
                self.assertEqual(stats["targets"]["64 deduct_total_end"]["count"], 0)
                self.assertFalse(stats["target_trainable"]["64 deduct_total_end"])

    def model_frame(self):
        return pd.DataFrame({
            "SectionUniqueID": ["001", "002", "003", "004"],
            "_source_file_start": ["a.csv", "a.csv", "b.csv", "b.csv"],
            "Network name_start": ["site-a", "site-a", "site-b", "site-b"],
            "Branch   Name_start": ["branch-a", "branch-a", "branch-b", "branch-b"],
            "network-name_start": ["network-a", "network-a", "network-b", "network-b"],
            "Section ID_start": [11, 11, 22, 22],
            "group-id_start": [101, 101, 202, 202],
            "Most recent Major MR DATE ._start": ["2017-01-01", "2017-01-01", "2018-01-01", "2018-01-01"],
            "Years since Major MR_start": [1, 2, 3, 4],
            "Inspected Branch Use_start": ["runway", "taxiway", "runway", "taxiway"],
            "delta_days": [365, 365, 365, 365], "PCI_start": [95, 90, 85, 80],
            "fam_pcc_freeze_thaw deduct_start": [1, 2, 3, 4],
            "fam_pcc_freeze_thaw deduct_end": [2, 3, 5, 8],
            "export_gap_start": [0, 0, 0, 0], "export_gap_end": [0, 0, 0, 0],
            "pci_calc_start": [95, 90, 85, 80], "pci_only_pcc_freeze_thaw_start": [96, 91, 86, 81],
            "loss_shap_pcc_freeze_thaw_start": [4, 9, 14, 19],
            "loss_loo_pcc_freeze_thaw_start": [3, 8, 13, 18],
            "tdv_start": [5, 10, 15, 20], "maxcdv_start": [5, 10, 15, 20],
        })

    def test_pci_only_exports_remain_rate_targets_without_distress_gap_fields(self):
        source = self.raw / "pci_only.csv"
        pd.DataFrame([
            {"SectionUniqueID": surface + "-01", "Date": date, "PCI": pci,
             "Inspected Surface Type": surface, "IsConstruction": False}
            for surface in ("PCC", "APC", "AC")
            for date, pci in (("2019-01-01", 92), ("2021-01-01", 86))
        ]).to_csv(source, index=False)
        surfaces = ["PCC", "APC", "AC_AAC_ACC"]
        pipeline = self.pipeline([source], surfaces=surfaces, include_pci_rate=True)
        self.quiet(pipeline.ingest)
        for surface in surfaces:
            with self.subTest(surface=surface):
                for stage in (pipeline.pair, pipeline.location_rate, pipeline.climate,
                              pipeline.derive_targets, pipeline.calculate_pci):
                    self.quiet(stage, surface)
                curated = read_table(pipeline.path("06_curated", surface))
                self.assertEqual(len(curated), 1)
                self.assertFalse({"export_gap_start", "export_gap_end"} & set(curated))
                self.quiet(pipeline.modeling, surface)
                model = read_table(pipeline.path("07_modeling", surface))
                self.assertEqual(len(model), 1)
                self.assertAlmostEqual(float(model.DetRatePerYear.iloc[0]), -6 * 365 / 731)
                deducts = [column for column in model if column.endswith(" deduct_end")]
                self.assertGreater(len(deducts), 0)
                self.assertTrue(model[deducts].isna().all().all())
                audit = pd.read_csv(pipeline.out / f"07_modeling/{surface}_feature_audit.csv").set_index("column")
                self.assertEqual(audit.loc["DetRatePerYear", "disposition"], "TARGET")
                eligibility = pd.read_csv(pipeline.out / f"07_modeling/{surface}_target_eligibility.csv")
                rate = eligibility.loc[eligibility.target.eq("DetRatePerYear")]
                self.assertTrue(rate.eligible.all())
                self.assertEqual(rate.reason.tolist(), ["eligible"])
                absent = eligibility.loc[eligibility.target.isin(deducts)]
                self.assertFalse(absent.eligible.any())
                self.assertTrue(absent.reason.eq("invalid_or_unobserved_target").all())

    def test_normalized_identity_and_date_aliases_cannot_be_model_predictors(self):
        pipeline = self.pipeline(airfield_col="Network name_start")
        write_csv(pipeline.path("06_curated", "PCC"), self.model_frame())
        self.quiet(pipeline.modeling, "PCC")
        audit = pd.read_csv(pipeline.out / "07_modeling/PCC_feature_audit.csv").set_index("column")
        for col in ("Branch   Name_start", "network-name_start", "Section ID_start", "group-id_start",
                    "Most recent Major MR DATE ._start"):
            self.assertEqual(audit.loc[col, "disposition"], "DROP", col)
        self.assertEqual(audit.loc["Network name_start", "disposition"], "PARTITION")
        for col in ("PCI_start", "Years since Major MR_start", "Inspected Branch Use_start"):
            self.assertEqual(audit.loc[col, "disposition"], "KEEP", col)
        model = read_table(pipeline.path("07_modeling", "PCC"))
        self.assertEqual(model.partition_airfield.tolist(), ["site-a", "site-a", "site-b", "site-b"])
        self.assertNotIn("Branch   Name_start", model)

    def test_run_fitted_curve_outputs_are_excluded_but_recorded_start_state_survives(self):
        pipeline = self.pipeline(fit_deduct_curves=True, keep_distress=True)
        write_csv(pipeline.path("06_curated", "PCC"), self.model_frame())
        self.quiet(pipeline.modeling, "PCC")
        audit = pd.read_csv(pipeline.out / "07_modeling/PCC_feature_audit.csv").set_index("column")
        for col in ("pci_calc_start", "pci_only_pcc_freeze_thaw_start", "loss_shap_pcc_freeze_thaw_start",
                    "loss_loo_pcc_freeze_thaw_start", "tdv_start", "maxcdv_start"):
            self.assertEqual(audit.loc[col, "disposition"], "DROP", col)
            self.assertEqual(audit.loc[col, "reason"], "run_fitted_curve_uses_all_rows", col)
        for col in ("PCI_start", "fam_pcc_freeze_thaw deduct_start"):
            self.assertEqual(audit.loc[col, "disposition"], "KEEP", col)


if __name__ == "__main__":
    unittest.main()
