"""Probe exact prompt tokens with the frozen Inkling Mini-to-Small ridge.

Read a JSON request from stdin or --request FILE:
    {"prompt": "The bank approved the loan.", "position": 1, "visit": 30}
Positions are zero-based. Visits are one-based. Raw text is encoded without a
chat template or extra special tokens. Tokenize first to choose a subword.

    python -m scripts.inkling_token_probe tokenize --tokenizer TOKENIZER_JSON < request.json
    python -m scripts.inkling_token_probe run --request request.json \
      --tokenizer /models/Mini/tokenizer.json --tokenizer-pin MODEL@COMMIT \
      --mini-model /models/Mini --mini-revision MINI_COMMIT \
      --small-model /models/Small --small-revision SMALL_COMMIT \
      --ridge /ridge --output /results/probe --engine-config /engine.json

Run in the pinned packed-vLLM environment used by inkling_training_cli, with
eight free GPUs for Small. Each model runs in its own child process, sequentially.
The capture command runs one role, allowing separate hosts to write the same
capture layout. Transfer the resulting captures/{mini,small} directories to
one output directory before score. Fresh output paths are required for capture.
stdout contains the result JSON; child output is redirected to role log files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_request(path):
    request = json.loads(sys.stdin.read() if path == "-" else Path(path).read_text())
    require(isinstance(request, dict) and isinstance(request.get("prompt"), str),
            "request needs a prompt string")
    require(bool(request["prompt"].strip()), "prompt is empty")
    return request


def tokenize(request, tokenizer_path):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    encoded = tokenizer.encode(request["prompt"], add_special_tokens=False)
    require(bool(encoded.ids), "prompt has no tokens")
    tokens = [
        dict(position=i, id=token, piece=piece, start=start, end=end,
             text=request["prompt"][start:end])
        for i, (token, piece, (start, end)) in enumerate(
            zip(encoded.ids, encoded.tokens, encoded.offsets, strict=True))
    ]
    return dict(prompt=request["prompt"], tokens=tokens)


def prepare(args, request):
    from scripts.inkling_ridge_fit import digest

    tokenized = tokenize(request, args.tokenizer)
    position, visit = request.get("position"), request.get("visit", 30)
    require(type(position) is int and 0 <= position < len(tokenized["tokens"]),
            "position must identify a token in this prompt")
    require(type(visit) is int and 1 <= visit <= 48, "visit must be an integer from 1 to 48")
    require("@" in args.tokenizer_pin, "tokenizer-pin must contain model ID and immutable revision")
    ids = [t["id"] for t in tokenized["tokens"]]
    row = dict(id="token-probe-" + digest(ids)[:24], split="select",
               prompt=request["prompt"],
               prompt_sha256=hashlib.sha256(request["prompt"].encode()).hexdigest(),
               input_ids=ids, input_ids_sha256=digest(ids), tokenizer=args.tokenizer_pin)
    result = dict(**tokenized, position=position, visit=visit, document=row)
    args.output.mkdir(parents=True, exist_ok=True)
    record = args.output / "request.json"
    if record.exists():
        require(json.loads(record.read_text()) == result, "output belongs to a different request")
    else:
        record.write_text(json.dumps(result, indent=2) + "\n")
    (args.output / "documents.jsonl").write_text(json.dumps(row) + "\n")
    return result


def capture(args, request, role):
    model = getattr(args, role + "_model")
    revision = getattr(args, role + "_revision")
    require(model is not None and model.is_dir() and revision, f"{role} needs a local model and revision")
    raw = args.output / ("raw-" + role)
    require(not raw.exists(), f"{raw} already exists; use a fresh output directory")
    command = [
        sys.executable, "-m", "kvt_vllm.inkling_training_cli",
        "--role", role, "--model", str(model), "--revision", revision,
        "--tp", "1" if role == "mini" else "8", "--split", "select",
        "--documents", str(args.output / "documents.jsonl"),
        "--length", str(len(request["tokens"])), "--stride", "1",
        "--raw", str(raw), "--output", str(args.output / "captures"),
        "--gpu-memory-utilization", ".85" if role == "mini" else ".96",
    ]
    if args.engine_config:
        command.extend(["--engine-config", str(args.engine_config)])
    log = args.output / (role + ".log")
    with log.open("w") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
    require(result.returncode == 0, f"{role} capture failed; inspect {log}")


def geometry(source, target, mapped):
    import torch
    import torch.nn.functional as functional

    target, mapped = target.double(), mapped.double()
    require(bool(torch.isfinite(target).all() and torch.isfinite(mapped).all()),
            "nonfinite native or mapped vector")
    target_norm, mapped_norm = target.norm(), mapped.norm()
    require(bool(target_norm > 0 and mapped_norm > 0), "zero vector has undefined angle")
    cosine = functional.cosine_similarity(target[None], mapped[None])[0].clamp(-1, 1)
    # A target-axis basis preserves target/prediction angle and lengths in 2D.
    along = torch.dot(mapped, target) / target_norm
    perpendicular = (mapped.square().sum() - along.square()).clamp_min(0).sqrt()
    return dict(
        cosine=float(cosine), angle_degrees=float(torch.rad2deg(torch.acos(cosine))),
        relative_mse=float((mapped - target).square().sum() / target.square().sum()),
        rms_ratio=float(mapped_norm / target_norm),
        mini=source.float().tolist(), small=target.float().tolist(), mapped=mapped.float().tolist(),
        small_xyz=[float(target_norm), 0.0, 0.0],
        mapped_xyz=[float(along), float(perpendicular), 0.0],
    )


def score(args, request):
    import torch

    from scripts.inkling_ridge_capture import source_visits
    from scripts.inkling_ridge_fit import digest, file_digest, load_shard

    torch.set_num_threads(4)
    row, position, visit = request["document"], request["position"], request["visit"] - 1
    verified, metadata, shared, roots, selected_row = {}, {}, {}, {}, {}
    index = json.loads((args.ridge / "index.json").read_text())
    expected = index["run"]["provenance"]
    for role in ("mini", "small"):
        roots[role] = args.output / "captures" / role / digest(row["id"])
        meta = json.loads((roots[role] / "metadata.json").read_text())
        metadata[role] = meta
        settings = meta["settings"]
        require(settings["role"] == role and settings["document_id"] == row["id"]
                and settings["text_sha256"] == row["prompt_sha256"]
                and settings["input_ids_sha256"] == row["input_ids_sha256"]
                and settings["tokenizer"] == row["tokenizer"],
                f"{role} capture does not match request")
        require(settings["model"]["revision"] == expected[role]["revision"],
                f"{role} revision differs from fitted mapper")
        shared[role] = load_shard(roots[role], meta["shared"], verified)
        require(torch.equal(shared[role]["input_ids"], torch.tensor(row["input_ids"])),
                f"{role} token IDs differ")
        positions = shared[role]["positions"]
        stride = settings.get("stride", 1)
        require(type(stride) is int and stride > 0, f"{role} capture has invalid stride")
        require(torch.equal(positions, torch.arange(0, len(row["input_ids"]), stride)),
                f"{role} capture positions differ from its recorded stride")
        matches = (positions == position).nonzero(as_tuple=True)[0]
        require(len(matches) == 1, f"{role} capture did not save token position {position}")
        selected_row[role] = int(matches[0])
    expected_tokenizer = expected["tokenizer"]
    require(row["tokenizer"] == expected_tokenizer["id"] + "@" + expected_tokenizer["revision"],
            "tokenizer pin differs from fitted mapper")
    sources = source_visits(metadata["mini"]["visits"], metadata["small"]["visits"], visit)
    results = {}
    for state in ("cached_k", "cached_v"):
        key = f"{visit}.{state}"
        checkpoint = load_shard(args.ridge, index["maps"][key], verified)
        spec = checkpoint["metadata"]["map"]
        require(spec["source_visits"] == sources and spec["target_visit"] == visit
                and spec["state"] == state, "mapper source/target visits differ from captures")
        mini = torch.stack([
            load_shard(roots["mini"], metadata["mini"]["states"][f"{source}.{state}"], verified)[selected_row["mini"]]
            for source in sources
        ])
        target = load_shard(
            roots["small"], metadata["small"]["states"][key], verified)[selected_row["small"]]
        embedding = shared["mini"]["embeddings"][selected_row["mini"]]
        features = torch.cat((mini.flatten(), embedding.flatten())).float()
        weight = checkpoint["W"]
        require(weight.shape == (len(features), len(target)), "mapper width mismatch")
        mapped = (features @ weight.float()).bfloat16().float()
        results[state] = geometry(mini[0], target, mapped)
        results[state]["checkpoint_sha256"] = index["maps"][key]["sha256"]
    output = dict(
        format="inkling-token-probe-v1", prompt=request["prompt"],
        token=request["tokens"][position], visit=visit + 1,
        attention=metadata["small"]["visits"][visit]["type"],
        source_visits=[s + 1 for s in sources], states=results,
        provenance=dict(
            ridge_index_sha256=file_digest(args.ridge / "index.json"),
            models={r: metadata[r]["settings"]["model"] for r in metadata},
            tokenizer=row["tokenizer"], input_ids_sha256=row["input_ids_sha256"],
            prediction_precision="FP32 matrix multiply rounded to BF16",
            scope="native unpooled per-token cache",
        ),
    )
    from scripts.inkling_ridge_fit import atomic_save
    atomic_save(args.output / "result.json", output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("tokenize", "capture", "score", "run"))
    parser.add_argument("--request", default="-", help="JSON file or - for stdin")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--tokenizer-pin")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ridge", type=Path)
    parser.add_argument("--position", type=int, help="score another captured zero-based token")
    parser.add_argument("--visit", type=int, help="score another captured one-based visit")
    parser.add_argument("--role", choices=("mini", "small"))
    parser.add_argument("--engine-config", type=Path)
    for role in ("mini", "small"):
        parser.add_argument("--" + role + "-model", type=Path)
        parser.add_argument("--" + role + "-revision")
    args = parser.parse_args()
    if args.command == "score":
        require(args.output is not None and args.ridge is not None, "score needs --output and --ridge")
        request = json.loads((args.output / "request.json").read_text())
        if args.position is not None:
            require(0 <= args.position < len(request["tokens"]), "position outside captured prompt")
            request["position"] = args.position
        if args.visit is not None:
            require(1 <= args.visit <= 48, "visit must be 1 through 48")
            request["visit"] = args.visit
        result = score(args, request)
    else:
        require(args.tokenizer is not None, "--tokenizer is required")
        request = read_request(args.request)
        if args.command == "tokenize":
            result = tokenize(request, args.tokenizer)
        else:
            require(args.output is not None and args.tokenizer_pin, "capture/run need --output and --tokenizer-pin")
            if args.command == "run":
                require(args.ridge is not None, "run needs --ridge")
            require(args.command != "capture" or args.role, "capture needs --role")
            roles = ("mini", "small") if args.command == "run" else (args.role,)
            for role in roles:
                model = getattr(args, role + "_model")
                revision = getattr(args, role + "_revision")
                require(model is not None and model.is_dir() and revision,
                        f"{role} needs a local model and revision")
            if args.command == "run":
                index = json.loads((args.ridge / "index.json").read_text())
                provenance = index["run"]["provenance"]
                for role in roles:
                    require(getattr(args, role + "_revision") == provenance[role]["revision"],
                            f"{role} revision differs from fitted mapper")
                pin = provenance["tokenizer"]
                require(args.tokenizer_pin == pin["id"] + "@" + pin["revision"],
                        "tokenizer pin differs from fitted mapper")
            prepared = prepare(args, request)
            for role in roles:
                capture(args, prepared, role)
            result = score(args, prepared) if args.command == "run" else dict(captured=args.role, output=str(args.output))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
