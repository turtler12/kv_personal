"""Private marker-routing benchmark used only by the isolated LoRA mapper experiment."""

from __future__ import annotations

from kvt.evals.benches import sources
from kvt.evals.benches.core import BenchBase, Record


def _records(file_name: str, split: str) -> list[Record]:
    rec = sources.raw_json(f"taskdata/{file_name}")
    contexts = {str(d["doc_id"]): str(d["context"]) for d in rec["docs"]}
    return [
        Record(
            id=str(row["id"]),
            fields={"context": contexts[str(row["doc_id"])], "question": str(row["question"])},
            gold=str(row["answer"]),
            doc=str(row["doc_id"]),
        )
        for row in rec[split]
    ]


class MarkerBench(BenchBase):
    """Read stage-two validation rows from the frozen mapper-fit task file."""

    def _load_eval(self, rules):
        return _records("marker-v1.json", "val")


class MarkerTestBench(BenchBase):
    """Read prompt-template test rows never used by mapper fitting or selection."""

    def _load_eval(self, rules):
        return _records("marker-test-v1.json", "test")
