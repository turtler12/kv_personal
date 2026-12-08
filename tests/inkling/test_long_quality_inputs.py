import json
import sys
from types import SimpleNamespace

from scripts import inkling_long_quality_inputs as p


class CharacterTokenizer:
    @classmethod
    def from_file(cls, path):
        return cls()

    def no_padding(self):
        pass

    def no_truncation(self):
        pass

    def encode(self, text, **kwargs):
        return SimpleNamespace(ids=list(map(ord, text)), offsets=[(i, i + 1) for i in range(len(text))])

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


def test_predeclared_nine_disjoint_cells_and_no_quality_selection():
    s = p.specification()
    assert len(s["cells"]) == 9 and {x["window"] for x in s["cells"]} == {65536, 131072, 262144}
    assert all({r["task"] for r in s["cells"] if r["window"] == w} == set(p.TASKS) for w in p.WINDOWS)
    assert all(x["index"] == 0 and x["num_samples"] == 1 and x["seed"] != 42 for x in s["cells"])
    assert s["generation"]["max_tokens"] == 128 and not s["official_website_comparison"]
    assert s["arms"] == ["native_mini", "native_small", "routed"] and not s["sealed_access"]


def test_frozen_runtime_selection_does_not_depend_on_reference_answers(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "WINDOWS", (4096, 8192, 16384))
    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=CharacterTokenizer))
    monkeypatch.setattr(p, "render", lambda messages, template: "H" * 12 + messages[0]["content"] + "Z")
    monkeypatch.setattr(p, "content_span", lambda messages, index, template, text: (12, len(text) - 1))
    tok = tmp_path / "models"
    for role in ("Mini", "Small"):
        (tok / role).mkdir(parents=True)
        (tok / role / "tokenizer.json").write_text("same")
        (tok / role / "chat_template.jinja").write_text("same")
    questions = dict(
        niah_single_1="What are all the special magic numbers for target mentioned in the provided text?",
        vt="Question: Find all variables that are assigned the value 12345 in the text above.",
        fwe="Question: Do not provide any explanation. What are the three most frequently appeared words?",
    )
    for c in p.specification()["cells"]:
        q = questions[c["task"]]
        size = c["window"] - 192 - 13
        text = ("noise " * size)[: size - len(q)] + q
        d = tmp_path / "raw" / str(c["window"]) / c["task"]
        d.mkdir(parents=True)
        (d / "validation.jsonl").write_text(
            json.dumps(dict(index=537 if c["task"] == "niah_single_1" else 0, input=text, outputs=["ORIGINAL_GOLD"], answer_prefix="Answer:", length=len(text)))
            + "\n"
        )
    first = p.build(tmp_path / "raw", tok, tmp_path / "one", dict(upstream_commit=p.RULER_COMMIT))
    for file in (tmp_path / "raw").rglob("validation.jsonl"):
        v = json.loads(file.read_text())
        v["outputs"] = ["DIFFERENT_GOLD"]
        file.write_text(json.dumps(v) + "\n")
    second = p.build(tmp_path / "raw", tok, tmp_path / "two", dict(upstream_commit=p.RULER_COMMIT))
    assert first["plan_sha256"] == second["plan_sha256"]
    assert (tmp_path / "one/runtime-plan.json").read_bytes() == (tmp_path / "two/runtime-plan.json").read_bytes()
    assert (tmp_path / "one/routes.json").read_bytes() == (tmp_path / "two/routes.json").read_bytes()
    assert (tmp_path / "one/references.json").read_bytes() != (tmp_path / "two/references.json").read_bytes()
    assert first["unique_prompt_ids"] == 9 and first["task_mix_identical_at_every_length"]
    assert "ORIGINAL_GOLD" not in (tmp_path / "one/runtime-plan.json").read_text()
    for row in first["items"]:
        assert row["uid"].endswith(f"-{row['generator_index']}")
        assert 0.9 * row["window"] <= row["actual_prompt_tokens"] and row["actual_prompt_tokens"] + 128 <= row["window"]
