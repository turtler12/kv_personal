"""1018 Mistral protocol: zebralogic_cot = zebralogic items with the think benches' instruction (visible CoT)."""
from kvt import reason_benches as RB
from kvt.reason import REASON_BENCHES


def test_cot_instruction_is_the_think_instruction():
    assert RB._COT_INSTRUCTION == RB.THINK_INSTRUCTION
    assert "zebralogic_cot" in REASON_BENCHES and "zebralogic" in REASON_BENCHES


def test_cot_items_replace_only_the_answer_line(monkeypatch):
    item = RB.ReasonItem(id="p#q", context="Solve the following logic puzzle.\n\nPUZZLE",
                         question='Question: who?\nA. x\nB. y' + RB._ZEBRA_ANSWER_LINE, answer="B", meta={"size": "3x4"})
    monkeypatch.setattr(RB, "_zebra_items", lambda: [item])
    (c,) = RB._zebra_cot_items()
    assert (c.id, c.context, c.answer, c.meta) == (item.id, item.context, item.answer, item.meta)
    assert c.question == 'Question: who?\nA. x\nB. y' + RB.THINK_INSTRUCTION
    bench = REASON_BENCHES["zebralogic_cot"]
    assert bench.extract("blah\nAnswer: B") == "B" and bench.check("B", c)
