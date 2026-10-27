"""CPU tests for the task-adapter user-data and project foundation."""

from __future__ import annotations

import dataclasses
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kvt.task_project import (SCHEMA_VERSION, ModelPairConfig, ProjectConfig, ProjectState, TaskDataError,
                              TaskProject, TaskRow, TrainingConfig, baseline_variants, file_sha256, load_jsonl,
                              split_rows, write_json_atomic)


def _rows(groups: int = 30, per_group: int = 2) -> list[TaskRow]:
    return [TaskRow(id=f"item-{group:03d}-{item}", group_id=f"group-{group:03d}",
                    context=f"context {group} {item}", query=f"query {item}",
                    reference=f"answer {item}" if item % 2 else None, metadata={"group": group})
            for group in range(groups) for item in range(per_group)]


def _write_source(path: Path, rows: list[TaskRow]) -> None:
    path.write_text("".join(json.dumps(row.to_dict()) + "\n" for row in rows), encoding="utf-8")


class TaskRowTest(unittest.TestCase):
    def test_round_trip_version_and_digest(self) -> None:
        row = TaskRow("i", "g", "c", "q", reference="r", metadata={"nested": [1, True, None]})
        self.assertEqual(TaskRow.from_dict(row.to_dict()), row)
        self.assertEqual(row.to_dict()["schema"], SCHEMA_VERSION)
        self.assertEqual(len(row.digest()), 64)
        self.assertEqual(row.digest(), TaskRow.from_dict(row.to_dict()).digest())

    def test_strict_field_validation(self) -> None:
        base = {"id": "i", "group_id": "g", "context": "c", "query": "q"}
        for field in ("id", "group_id", "context", "query"):
            bad = dict(base)
            bad[field] = " \n"
            with self.subTest(field=field), self.assertRaises(TaskDataError):
                TaskRow.from_dict(bad)
        for bad in ({**base, "extra": 1}, {**base, "schema": "v0"}, {**base, "reference": 3},
                    {**base, "metadata": []}, {**base, "metadata": {"bad": float("nan")}}):
            with self.subTest(bad=bad), self.assertRaises(TaskDataError):
                TaskRow.from_dict(bad)
        with self.assertRaises(TaskDataError):
            TaskRow.from_dict({"id": "i"})

    def test_jsonl_rejects_duplicates_blank_and_invalid_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            row = TaskRow("i", "g", "c", "q")
            path.write_text(json.dumps(row.to_dict()) + "\n" + json.dumps(row.to_dict()) + "\n")
            with self.assertRaisesRegex(TaskDataError, "duplicate id"):
                load_jsonl(path)
            path.write_text(json.dumps(row.to_dict()) + "\n\n")
            with self.assertRaisesRegex(TaskDataError, "blank lines"):
                load_jsonl(path)
            path.write_text("{nope}\n")
            with self.assertRaisesRegex(TaskDataError, "invalid JSON"):
                load_jsonl(path)
            path.write_text("")
            with self.assertRaisesRegex(TaskDataError, "at least one"):
                load_jsonl(path)


class SplitTest(unittest.TestCase):
    def test_exact_deterministic_group_disjoint_split(self) -> None:
        rows = _rows(80, 2)
        splits, manifest = split_rows(rows, test_size=100)
        again, again_manifest = split_rows(list(reversed(rows)), test_size=100)
        self.assertEqual(manifest, again_manifest)
        self.assertEqual({name: [row.id for row in value] for name, value in splits.items()},
                         {name: [row.id for row in value] for name, value in again.items()})
        self.assertEqual(manifest.counts["test"], 100)
        groups = {name: {row.group_id for row in values} for name, values in splits.items()}
        self.assertFalse(groups["train"] & groups["val"])
        self.assertFalse(groups["train"] & groups["test"])
        self.assertFalse(groups["val"] & groups["test"])
        self.assertEqual(sum(manifest.counts.values()), len(rows))
        self.assertEqual(set(manifest.row_hashes), {"train", "val", "test"})
        self.assertEqual(len(manifest.dataset_hash), 64)
        self.assertTrue(all(len(value) == 64 for value in manifest.split_hashes.values()))

    def test_seed_changes_membership_but_not_counts(self) -> None:
        rows = _rows(100, 1)
        first, first_manifest = split_rows(rows, test_size=20, seed=0)
        second, second_manifest = split_rows(rows, test_size=20, seed=1)
        self.assertEqual(first_manifest.counts, second_manifest.counts)
        self.assertNotEqual({row.id for row in first["test"]}, {row.id for row in second["test"]})

    def test_whole_groups_make_impossible_exact_size_fail(self) -> None:
        with self.assertRaisesRegex(TaskDataError, "exactly 5"):
            split_rows(_rows(10, 2), test_size=5)
        with self.assertRaises(TaskDataError):
            split_rows(_rows(3, 1), test_size=1)  # validation consumes all remaining groups
        for bad in (0, -1, True, 1.5):
            with self.subTest(test_size=bad), self.assertRaises(TaskDataError):
                split_rows(_rows(), test_size=bad)

    def test_duplicate_ids_rejected_even_for_constructed_rows(self) -> None:
        rows = _rows()
        with self.assertRaisesRegex(TaskDataError, "duplicate"):
            split_rows(rows + [rows[0]], test_size=10)


class ConfigTest(unittest.TestCase):
    def test_defaults_and_one_knob_variants(self) -> None:
        base = TrainingConfig()
        variants = baseline_variants()
        self.assertEqual([variant.id for variant in variants], ["B0", "B1", "B2", "B3", "B4", "B5"])
        self.assertEqual(variants[0].config, base)
        for variant in variants[1:]:
            changed = [field.name for field in dataclasses.fields(base)
                       if getattr(base, field.name) != getattr(variant.config, field.name)]
            self.assertEqual(len(changed), 1, variant.id)
        self.assertEqual(base.rank, 16)
        self.assertEqual(base.trace_tokens, 1024)
        self.assertEqual(base.max_item_views, 1280)
        self.assertEqual(base.effective_batch_size, 8)
        self.assertEqual(base.learning_rate, 3e-4)

    def test_configuration_round_trip_and_validation(self) -> None:
        config = ProjectConfig("support", ModelPairConfig("small", "big", "a", "b"), TrainingConfig(rank=32))
        self.assertEqual(ProjectConfig.from_dict(config.to_dict()), config)
        for kwargs in ({"rank": 0}, {"seed": -1}, {"learning_rate": 0}, {"warmup_fraction": 1},
                       {"weight_decay": -1}, {"task_ce_weight": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(TaskDataError):
                TrainingConfig(**kwargs)
        with self.assertRaises(TaskDataError):
            ModelPairConfig("", "big")


class StateAndProjectTest(unittest.TestCase):
    def test_state_machine_is_sequential_and_idempotent(self) -> None:
        state = ProjectState()
        state = state.advance("prepared", {"dataset_hash": "abc"})
        self.assertEqual(state.completed, ("created",))
        same = state.advance("prepared", {"other": "value"})
        self.assertEqual(same.stage, "prepared")
        self.assertEqual(same.artifacts, {"dataset_hash": "abc", "other": "value"})
        with self.assertRaises(TaskDataError):
            state.advance("trained")
        state = state.advance("traces").advance("trained").advance("evaluated").advance("packaged")
        self.assertEqual(state.completed, ("created", "prepared", "traces", "trained", "evaluated"))
        self.assertEqual(ProjectState.from_dict(state.to_dict()), state)

    def test_atomic_write_replaces_and_cleans_temporary_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "record.json"
            write_json_atomic(path, {"b": 2, "a": 1})
            before = file_sha256(path)
            self.assertEqual(path.read_text(), '{"a":1,"b":2}\n')
            write_json_atomic(path, {"a": 3})
            self.assertNotEqual(file_sha256(path), before)
            self.assertEqual(list(path.parent.glob("*.tmp")), [])
            with mock.patch("kvt.task_project.os.replace", side_effect=OSError("crash")):
                with self.assertRaises(OSError):
                    write_json_atomic(path, {"bad": True})
            self.assertEqual(json.loads(path.read_text()), {"a": 3})
            self.assertEqual(list(path.parent.glob(".*.tmp")), [])

    def test_prepare_persists_manifest_hashes_and_resumes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.jsonl"
            _write_source(source, _rows(80, 2))
            config = ProjectConfig("support")
            project = TaskProject.create(root / "project", config)
            self.assertEqual(project.load_config(), config)
            manifest = project.prepare(source, test_size=100)
            self.assertEqual(project.load_state().stage, "prepared")
            self.assertEqual(project.load_state().artifacts["dataset_hash"], manifest.dataset_hash)
            for split in ("train", "val", "test"):
                path = project.root / "data" / f"{split}.jsonl"
                loaded = load_jsonl(path)
                self.assertEqual(len(loaded), manifest.counts[split])
                self.assertEqual({row.id: row.digest() for row in loaded}, manifest.row_hashes[split])
            hashes = {path.name: file_sha256(path) for path in (project.root / "data").iterdir()}
            self.assertEqual(project.prepare(source, test_size=100), manifest)
            self.assertEqual(hashes, {path.name: file_sha256(path) for path in (project.root / "data").iterdir()})
            with self.assertRaisesRegex(TaskDataError, "different split"):
                project.prepare(source, test_size=98)
            self.assertEqual(TaskProject.create(project.root, config).load_state().stage, "prepared")
            with self.assertRaisesRegex(TaskDataError, "different configuration"):
                TaskProject.create(project.root, ProjectConfig("other"))


if __name__ == "__main__":
    unittest.main()
