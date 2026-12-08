"""Stock compiled Small full answers; parsing is CPU-only and official Inkling."""

import argparse
import json
import time
import urllib.request
from pathlib import Path

from scripts import inkling_vllm_native_timing as native
from scripts.inkling_compact_timing_runner import save


def collect(
    root,
    jobs,
    deployment,
    *,
    opener=urllib.request.urlopen,
    clock=time.perf_counter,
    answer_budget=128,
    maximum_answer_seconds=None,
):
    root = root / "answers"
    root.mkdir(exist_ok=False)
    for job in jobs:
        if job["generation"] != dict(max_tokens=answer_budget, temperature=0, seed=42):
            raise ValueError("stock answer generation differs from declared budget")
        ids = job["boundary"]["input_ids"]
        key = native.sha(native.canonical(job["uid"]))
        with (root / (key + ".intent.json")).open("x") as f:
            json.dump(dict(uid=job["uid"], actual_ids_sha256=job["boundary"]["input_ids_sha256"]), f)
        payload = dict(
            model=native.MODEL,
            prompt=ids,
            stream=True,
            stream_options=dict(include_usage=True),
            max_tokens=answer_budget,
            temperature=0,
            seed=42,
            n=1,
            return_token_ids=True,
            skip_special_tokens=False,
            spaces_between_special_tokens=False,
        )
        started = clock()
        row = dict(
            uid=job["uid"],
            actual_input_ids=ids,
            input_ids_sha256=job["boundary"]["input_ids_sha256"],
            original_input_ids_sha256=job["boundary"]["input_ids_sha256"],
            generation=job["generation"],
            deployment_sha256=native.sha(native.canonical(deployment)),
            model=native.MODEL,
            revision=native.REVISION,
            frames=[],
            status="error",
            client_ttft_ms=None,
            answer_streamed_first_token_ms=None,
            scope="stock compiled native Small full answer; independent of one-token timing",
        )
        tokens = []
        milestones = {}
        done = False
        finish = None
        usage = {}
        try:
            request = urllib.request.Request(
                native.URL + "/v1/completions",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            )
            with opener(request, timeout=min(1800, maximum_answer_seconds or 1800)) as response:
                for raw in response:
                    if maximum_answer_seconds is not None and clock() - started > maximum_answer_seconds:
                        raise TimeoutError("bounded native answer exceeded measured wall-time allowance")
                    line = raw.decode().strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        done = True
                        break
                    frame = json.loads(data)
                    row["frames"].append(frame)
                    if frame.get("error"):
                        raise ValueError(frame["error"])
                    if frame.get("usage"):
                        usage = frame["usage"]
                    for choice in frame.get("choices", []):
                        new = choice.get("token_ids") or []
                        if new and row["answer_streamed_first_token_ms"] is None:
                            row["answer_streamed_first_token_ms"] = 1000 * (clock() - started)
                        tokens.extend(new)
                        if answer_budget != 128:
                            for count in (128, 256, 512, 1024, 2048):
                                if len(tokens) >= count and count not in milestones:
                                    milestones[count] = 1000 * (clock() - started)
                        if choice.get("finish_reason"):
                            finish = choice["finish_reason"]
            if not (
                done
                and finish in {"stop", "length"}
                and 0 < len(tokens) <= answer_budget
                and usage.get("prompt_tokens") == len(ids)
                and usage.get("completion_tokens") == len(tokens)
            ):
                raise ValueError("stock full answer omitted actual token/usage/terminal proof")
            row.update(status="ok", token_ids=tokens, finish_reason=finish, usage=usage)
        except Exception as e:
            row["error"] = repr(e)
        row["answer_end_to_end_ms"] = 1000 * (clock() - started)
        if answer_budget != 128:
            row["stream_profile"] = dict(
                token_milestones_ms=milestones,
                milestone_semantics="first received frame reaching token count",
                maximum_answer_seconds=maximum_answer_seconds,
                observed_token_count=len(tokens),
                observed_token_ids=tokens,
            )
        save(root / (key + ".raw.json"), row)
        if row["status"] != "ok":
            raise ValueError(row)


def parse(directory, inputs, model, *, expected_count=2):
    from types import SimpleNamespace

    from transformers import AutoTokenizer

    from kvt_vllm.inkling_pilot import parsed_quality

    bundle = json.loads(inputs.read_text())
    jobs = {j["uid"]: j for j in bundle["plan"]["items"]}
    tokenizer = AutoTokenizer.from_pretrained(str(model), trust_remote_code=True, local_files_only=True)
    token_provider = SimpleNamespace(get_tokenizer=lambda: tokenizer)
    files = list((directory / "answers").glob("*.raw.json"))
    if len(files) != expected_count:
        raise ValueError("stock natural answer count differs from frozen request subset")
    for file in files:
        raw = json.loads(file.read_text())
        job = jobs[raw["uid"]]
        if raw["actual_input_ids"] != job["boundary"]["input_ids"] or raw["generation"] != job["generation"]:
            raise ValueError("stock answer differs from original frozen native request")
        response = parsed_quality(
            token_provider,
            job,
            SimpleNamespace(token_ids=raw["token_ids"], finish_reason=raw["finish_reason"]),
            raw["revision"],
        )
        record = dict(
            raw,
            terminal=dict(response=response, token_ids=raw["token_ids"], actual_input_ids=raw["actual_input_ids"]),
            official_parser="installed pinned vLLM Inkling ReasoningParserManager",
            cpu_only_parsing=True,
        )
        save(file.with_name(file.name.replace(".raw.json", ".json")), record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--expected-count", type=int, default=2)
    a = p.parse_args()
    parse(a.directory, a.inputs, a.model, expected_count=a.expected_count)
