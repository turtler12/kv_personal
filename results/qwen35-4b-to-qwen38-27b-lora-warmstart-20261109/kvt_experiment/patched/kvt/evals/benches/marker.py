"""Private marker-routing benchmark used only by the isolated LoRA mapper experiment."""

from __future__ import annotations

from kvt.evals.benches import sources
from kvt.evals.benches.core import BenchBase, Record


class MarkerBench(BenchBase):
    """Read evaluation rows from the same frozen taskdata file used for traces."""

    def _load_eval(self, rules):
        rec = sources.raw_json("taskdata/marker-v1.json")
        contexts = {str(d["doc_id"]): str(d["context"]) for d in rec["docs"]}
        return [
            Record(
                id=str(row["id"]),
                fields={"context": contexts[str(row["doc_id"])], "question": str(row["question"])},
                gold=str(row["answer"]),
                doc=str(row["doc_id"]),
            )
            for row in rec["val"]
        ]
