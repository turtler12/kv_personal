"""LoCoMo (``locomo``; Maharana et al., 2024, "Evaluating Very Long-Term Conversational Memory of LLM Agents") as a REAL
multi-turn chat (user decision 2026-10-24: the canonical long-conversation eval next to MRCR).

Data pin ``eval-locomo-v1`` = ``snap-research/locomo`` @ 3eb6f2c585f5 ``data/locomo10.json`` as published (10
conversations between two people, 19-32 sessions each with a ``session_<k>_date_time``; 1,986 QA), never fetched by
an eval (:func:`build_pin` stores a file fetched elsewhere after checking its sha256).

* **Items** = every QA; ids ``<sample_id>-<qa index>``, ``doc`` = the conversation (the bootstrap cluster). Canonical
  order (v2, user 2026-10-24: "n=100 (or whatever n) is a SUBSET"; :func:`subset_order`): every prefix is a
  representative subset of the whole set — the conversations round-robin (10 per conversation in the first 100), and
  within each conversation its categories interleaved in proportion to their counts (v1 took conversation by
  conversation in QA order: the 100-item screen was one conversation, its QAs grouped by category). Categories exactly as the official
  ``task_eval/evaluation.py`` scores them and the paper's Table 5 counts them: 1 multi-hop (282), 2 temporal (321),
  3 open-domain (96), 4 single-hop (841), 5 adversarial (446) (``meta["category"]``, the plot split).
* **History** (the mapped piece; :class:`kvt.models.chat.Message` turns, rendered in each decoding model's own template
  like MRCR): every dialogue turn in session order, the speaker of the conversation's FIRST turn as ``user`` and the
  other as ``assistant`` (6 of the 10 conversations open with ``speaker_b``, and every chat format opens with a user
  turn). A session's first turn starts with the session header (``globals [benches.locomo] session_header``,
  ``"[<date_time>] "``); a turn that shares a photo ends with ``photo`` (``" [shares a photo: <blip_caption>]"``: the
  BLIP-2 caption, the paper's text-only setting). Within a session the speakers alternate; where one speaker also opens
  the next session, the two turns are one message joined by ``merge``. A trailing turn of the user-side speaker is left
  out (the chat must end with an assistant turn before the native final ask; 3 conversations end that way, their last
  turn a closing remark that no QA cites, which the loader checks).
* **Question** (``fields["question"]``, the eval's ``question`` template wraps it in the official ``QA_PROMPT`` of
  ``task_eval/hf_llm_utils.py``) = the QA question, + ``temporal_suffix`` for category 2, + ``adversarial_suffix``
  with the two options for category 5: ``not_available`` and the ``adversarial_answer``, in the order of
  sha256(salt NUL id) (the official code draws ``random.random()`` unseeded; ``meta["option_a"]`` / ``["option_b"]``).
* ``gold`` = the reference answer (str; category 5: ``not_available``, the option the official rule accepts).

Scorer: ``kvt.scoring.locomo`` (the official post-processing + F1 rules).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from kvt import paths
from kvt.evals.benches.core import BenchBase, Record, salted_sha

if TYPE_CHECKING:
    from kvt.config.schema import GlobalsConfig
    from kvt.models.chat import Message

__all__ = ["CATEGORY", "LOCOMO_FILE", "LOCOMO_PIN", "LocomoBench", "build_pin", "conversation_history"]

LOCOMO_PIN = "eval-locomo-v1"
LOCOMO_REPO = ("snap-research/locomo", "3eb6f2c585f5e1699204e3c3bdf7adc5c28cb376")
LOCOMO_FILE = "locomo/3eb6f2c585f5/locomo10.json"
LOCOMO_SHA256 = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
CATEGORY = {"1": "multi-hop", "2": "temporal", "3": "open-domain", "4": "single-hop", "5": "adversarial"}
"""The numeric ``category`` of a QA -> its name (official evaluation.py: 1 split on commas = multi-hop, 5 adversarial,
2 the DATE hint = temporal; the paper's Table 5 counts 841 single-hop = category 4, 96 open-domain = category 3)."""
_SESSION = re.compile(r"session_(\d+)")
_DIA = re.compile(r"D\d+:\d+")


def pin_file(rel: str = LOCOMO_FILE):  # noqa: ANN201 - a Path
    p = paths.hot(f"{paths.data_rel(LOCOMO_PIN)}/{rel}")
    if not p.is_file():
        raise FileNotFoundError(f"{p} missing: data pin {LOCOMO_PIN!r} lacks {rel} (restore the pin; evals never fetch)")
    return p


def _turn_text(t: Mapping[str, Any], photo: str) -> str:
    text = str(t["text"])
    return text + photo.format(caption=t["blip_caption"]) if "blip_caption" in t else text


def conversation_history(conv: Mapping[str, Any], limits: Mapping[str, object]
                         ) -> tuple[tuple[Message, ...], tuple[str, ...]]:
    """(the chat history, the dia_ids of the trailing user-side turns left out) of one LoCoMo ``conversation`` (module
    doc), with ``limits`` = ``globals [benches.locomo]`` (``session_header`` / ``photo`` / ``merge``)."""
    from kvt.models.chat import Message

    header, photo, merge = str(limits["session_header"]), str(limits["photo"]), str(limits["merge"])
    sessions = sorted(int(m.group(1)) for k in conv if (m := _SESSION.fullmatch(k)))
    turns: list[tuple[str, str, list[str]]] = []          # (speaker, content, dia_ids), consecutive speakers merged
    for k in sessions:
        for i, t in enumerate(conv[f"session_{k}"]):
            text = _turn_text(t, photo)
            if i == 0:
                text = header.format(date_time=conv[f"session_{k}_date_time"]) + text
            if turns and turns[-1][0] == t["speaker"]:
                if i != 0:
                    raise ValueError(f"locomo: two turns of {t['speaker']!r} in a row inside session {k}")
                turns[-1] = (turns[-1][0], turns[-1][1] + merge + text, [*turns[-1][2], str(t["dia_id"])])
            else:
                turns.append((str(t["speaker"]), text, [str(t["dia_id"])]))
    if {s for s, _, _ in turns} != {conv["speaker_a"], conv["speaker_b"]}:
        raise ValueError(f"locomo: speakers {sorted({s for s, _, _ in turns})} != speaker_a / speaker_b")
    user = turns[0][0]
    dropped: list[str] = []
    while turns and turns[-1][0] == user:
        dropped = turns.pop()[2] + dropped
    return tuple(Message("user" if s == user else "assistant", c) for s, c, _ in turns), tuple(dropped)


def _question(qa: Mapping[str, Any], rid: str, limits: Mapping[str, object]) -> tuple[str, dict[str, str], str]:
    """(question text, extra meta, gold) of one QA (module doc)."""
    cat = str(qa["category"])
    q = str(qa["question"])
    if cat == "2":
        return q + str(limits["temporal_suffix"]), {}, str(qa["answer"])
    if cat == "5":
        na, adv = str(limits["not_available"]), str(qa["adversarial_answer"])
        a, b = (na, adv) if int(salted_sha(str(limits["salt"]), rid)[0], 16) % 2 == 0 else (adv, na)
        return q + str(limits["adversarial_suffix"]).format(a=a, b=b), {"option_a": a, "option_b": b}, na
    return q, {}, str(qa["answer"])


def subset_order(records: list[Record], salt: str) -> list[Record]:
    """The canonical item order (module doc): within each conversation (``meta["conv"]``, first-appearance order) its
    QAs interleave the categories in proportion to their counts — step i takes the category furthest behind its share
    (i x count / total - taken), ties by the salted sha of each category's next QA, and each category's QAs go in
    sha256(salt NUL id) order — then the conversations are taken round-robin (the k-th QA of each conversation in
    turn; a finished conversation drops out). So the first n items of the order hold ~n / 10 QAs per conversation in
    each conversation's own category mix."""
    convs: dict[str, dict[str, list[Record]]] = {}
    for r in records:
        convs.setdefault(r.meta["conv"], {}).setdefault(r.meta["cat"], []).append(r)
    per_conv = []
    for cats in convs.values():
        queues = {c: sorted(rs, key=lambda r: salted_sha(salt, r.id)) for c, rs in cats.items()}
        total, taken, seq = sum(len(q) for q in queues.values()), dict.fromkeys(queues, 0), []
        for i in range(1, total + 1):
            c = max((c for c in queues if taken[c] < len(queues[c])),
                    key=lambda c: (i * len(queues[c]) / total - taken[c], salted_sha(salt, queues[c][taken[c]].id)))
            seq.append(queues[c][taken[c]])
            taken[c] += 1
        per_conv.append(seq)
    return [seq[k] for k in range(max(map(len, per_conv), default=0)) for seq in per_conv if k < len(seq)]


@dataclass
class LocomoBench(BenchBase):
    """The LoCoMo QA set over its conversations as chat histories (module doc)."""

    version: str = "v2"          # v2: the subset order (conversations round-robin, categories in proportion)

    def _load_eval(self, rules: GlobalsConfig) -> list[Record]:
        limits = self.limits(rules)
        out: list[Record] = []
        for sample in json.loads(pin_file().read_text()):
            sid = str(sample["sample_id"])
            history, dropped = conversation_history(sample["conversation"], limits)
            for j, qa in enumerate(sample["qa"]):
                if set(_DIA.findall(" ".join(map(str, qa["evidence"])))) & set(dropped):
                    raise ValueError(f"locomo {sid} QA {j}: its evidence cites a left-out trailing turn {dropped}")
                rid = f"{sid}-{j}"
                cat = str(qa["category"])
                if cat not in CATEGORY:
                    raise ValueError(f"locomo {rid}: unknown category {cat!r}")
                question, extra, gold = _question(qa, rid, limits)
                out.append(Record(id=rid, doc=f"document:{sid}", fields={"question": question}, gold=gold,
                                  meta={"category": CATEGORY[cat], "cat": cat, "conv": sid, "qa": str(j),
                                        "evidence": ",".join(map(str, qa["evidence"])), **extra},
                                  history=history))
        return subset_order(out, str(limits["order_salt"]))


def conversations_text() -> list[tuple[str, str]]:
    """(sample_id, every turn text + caption + QA question / answer of the conversation, one per line) of the pinned
    file: what the training-data builders decontaminate against (word 13-grams; ``scripts/longdoc_units_export.py``,
    ``kvt.data.selfstudy_build``)."""
    out = []
    for sample in json.loads(pin_file().read_text()):
        conv = sample["conversation"]
        lines = [_turn_text(t, " {caption}") for k in conv if _SESSION.fullmatch(k) for t in conv[k]]
        lines += [f"{qa['question']} {qa.get('answer', '')} {qa.get('adversarial_answer', '')}" for qa in sample["qa"]]
        out.append((str(sample["sample_id"]), "\n".join(lines)))
    return out


# ------------------------------------------------------------------------------------------------- the data pin
def build_pin(src: str) -> None:
    """Store ``src`` (``data/locomo10.json`` of :data:`LOCOMO_REPO`, fetched elsewhere, e.g. ``curl -L -o <src>
    https://raw.githubusercontent.com/snap-research/locomo/<commit>/data/locomo10.json``) as ``<hot>/data/
    eval-locomo-v1/<LOCOMO_FILE>`` + ``MANIFEST.json`` (size + sha256, provenance); refuses a file whose sha256 is not
    :data:`LOCOMO_SHA256` and an existing pin. Then ``kvt push data/eval-locomo-v1`` copies it to durable."""
    import hashlib
    import shutil
    import time
    from pathlib import Path

    from kvt.store.atomic import write_json_atomic

    sha = hashlib.sha256(Path(src).read_bytes()).hexdigest()
    if sha != LOCOMO_SHA256:
        raise ValueError(f"{src}: sha256 {sha} is not the pinned locomo10.json ({LOCOMO_SHA256})")
    root = paths.hot(paths.data_rel(LOCOMO_PIN))
    if (root / "MANIFEST.json").exists():
        raise FileExistsError(f"{root}: the pin exists (never overwrite a pin)")
    dst = root / LOCOMO_FILE
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    data = json.loads(dst.read_text())
    cats: dict[str, int] = {}
    for s in data:
        for qa in s["qa"]:
            cats[CATEGORY[str(qa["category"])]] = cats.get(CATEGORY[str(qa["category"])], 0) + 1
    write_json_atomic(root / "MANIFEST.json", {
        "pin": LOCOMO_PIN, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": [{"path": LOCOMO_FILE, "sha256": sha, "size": dst.stat().st_size}],
        "source": "github.com", "conversations": len(data), "qa": sum(cats.values()), "qa_by_category": cats,
        "provenance": {"locomo": {"repo": f"https://github.com/{LOCOMO_REPO[0]}", "commit": LOCOMO_REPO[1],
                                  "file": "data/locomo10.json", "license": "CC BY-NC 4.0 (the repo's LICENSE.txt)",
                                  "paper": "Maharana et al., 2024, arXiv:2402.17753 (ACL 2024)"},
                       "fetch": f"curl -sfL https://raw.githubusercontent.com/{LOCOMO_REPO[0]}/{LOCOMO_REPO[1]}/"
                                "data/locomo10.json (lead VM, 2026-10-24)",
                       "builder": "python -m kvt.evals.benches.locomo build <locomo10.json>"}})
    print(LOCOMO_FILE, dst.stat().st_size, sha, cats, flush=True)


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 3 and sys.argv[1] == "build":
        build_pin(sys.argv[2])
    else:
        raise SystemExit("usage: python -m kvt.evals.benches.locomo build <locomo10.json>")
