"""Constants (numbers and string rules) that may live in ``kvt/`` code (SPEC 2); everything else is a hidden constant.

DECISIONS #33: anything that changes WHICH data is used, how it is tokenized, truncated, filtered, ordered or
supervised, or what the result is, is (a) a config field (hashed, no default, set in the presets), (b) a provenance
field of a pinned data file, (c) a numerics-only ``[speed]`` knob, or (d) a documented true constant. Only (c)/(d)
may be a code constant, and only when listed here with a category and the reason it cannot change a result.

Categories:

* ``definition``: a true constant of a method, format or device (a loss epsilon, the fp8 range, a unit).
* ``numerics``: memory / batching / chunking heuristics that change floats or speed, never which data or rule.
* ``ops``: process plumbing (timeouts, polling, heartbeats, retries of transport errors, exit codes, scheduling).
* ``check``: a value that only verifies or refuses (a pinned row count, a self-check tolerance, a plan margin).
* ``style``: plot appearance.
* ``speed``: the default of a ``SpeedConfig`` knob (DECISIONS #33 (c)).

Keys: ``<repo path>::<NAME>`` for module constants, ``<repo path>::<Class>.<name>`` for class attributes,
``<repo path>::salt '<literal>'`` / ``<repo path>::joiner '<literal>'`` for inline string rules. The
master list of what is NOT allowed is ``scratchpads/cleanup/hidden_constants.md`` (section 2a); its HID rows must
become fields, not entries here.
"""

from __future__ import annotations

from typing import Literal

Category = Literal["definition", "numerics", "ops", "check", "style", "speed"]

ALLOWED: dict[str, tuple[Category, str]] = {
    "kvt/models/qwen3_5_decode.py::SCRATCH": ("definition", "the decode page inactive rows write to (never read)"),
    "kvt/models/mla_dsa.py::PADDED_ROWS": ("numerics", "routed rows up to which the B300 grouped-GEMM stand-in pads "
                                                     "(one bmm) instead of looping per expert; same products"),
    "kvt/models/gqa.py::K_NORM_FLOOR": ("definition", "a post-RoPE key-norm weight below it is a numerical zero: its "
                                                      "key dim carries nothing and is 0 in the slot"),
    # ---- added by the fair-evals merge (2026-10-22) for constants other sessions put on lily (75d77c09, the
    # fast-moments / Qwen3.8 merges); memory / transfer sizing only, never which data or rule. Owners: confirm.
    "kvt/methods/ridge.py::SOLVE_GPU_SHARE": ("numerics", "GPU memory share of a host-resident solve (placement only)"),
    "kvt/stats/moments.py::PRODUCT_BLOCK_BYTES": ("numerics", "fp32 product block size (memory only)"),
    "kvt/stats/moments.py::STAGE_BYTES": ("numerics", "host-sum staging block size (memory / transfer only)"),
    "kvt/stats/moments.py::BATCH_SHARE": ("numerics", "GPU memory share of buffered doc features (batching only)"),
    "kvt/stats/moments.py::MAX_BATCH_DOCS": ("numerics", "cap of the moments_batch_docs 'auto' knob (batching only)"),
    "kvt/stats/moments.py::ALIGN": ("numerics", "column alignment of pieces / blocks (memory layout only)"),
    "kvt/stats/moments.py::COMM_BYTES": ("numerics", "broadcast block when sharded sums are gathered (transfer only)"),
    "kvt/store/sync.py::CHUNK": ("ops", "bytes per durable range read (sync plumbing)"),
    "kvt/store/sync.py::BIG": ("ops", "file size restored by parallel range reads (sync plumbing)"),
    "kvt/store/sync.py::READERS": ("ops", "parallel range reads per big restored file (geesefs ENOMEM above)"),
    "kvt/store/sync.py::SMALL_WORKERS": ("ops", "small files restored at once"),
    "kvt/store/sync.py::CHUNK_TIMEOUT_S": ("ops", "a hung durable range read is abandoned after this"),
    "kvt/store/sync.py::READ_RETRIES": ("ops", "retries of a transient durable read error"),
    "kvt/store/sync.py::DISPLACE_KEEP_MAX": ("ops", "displaced hot files above this are deleted"),
    # ---- analysis
    "kvt/analysis/plot.py::MAP_TINTS": ("style", "tint levels of a pair's 1st / 2nd / 3rd generic map bar"),
    "kvt/analysis/plot.py::BUCKET_EDGES": ("style", "by-length start buckets (powers of two), plotted items only"),
    "kvt/analysis/plot.py::BY_LENGTH_MIN_N": ("style", "items per by-length point (smaller buckets merge or drop)"),
    "kvt/analysis/plot.py::MAX_WIDTH_IN": ("style", "width cap of the bar figure (inches)"),
    "kvt/analysis/plot.py::LINE_COLS": ("style", "panels per row of the line plots (by-length, -bybucket)"),
    # ---- config
    "kvt/config/schema.py::SpeedConfig.rw_query_block": ("speed", "unused archived rwridge knob (pipeline digests)"),
    "kvt/config/schema.py::VllmServer.injection_min_ratio": ("check", "a mapped vLLM run fails when the server "
                                                             "injected less; serving only, never changes a row"),
    "kvt/config/schema.py::RunnerRules.decode_floor_rows_per_min": ("ops", "kvt status alert threshold only"),
    "kvt/config/schema.py::RunnerRules.decode_floor_after_s": ("ops", "kvt status alert grace only"),
    # ---- controls
    "kvt/controls/finetune.py::ACT_BYTES_PER_TOKEN_LAYER_DMODEL": (
        "numerics", "activation-size estimate for recompute 'auto' (memory only)"),
    "kvt/controls/finetune.py::ACT_SHARE": ("numerics", "recompute 'auto' threshold (memory only)"),
    "kvt/controls/finetune.py::_NO_SPEED": ("numerics", "controls' batching (batch 1, no token cap): speed only"),
    # ---- dist
    "kvt/dist/group.py::TIMEOUT_S": ("ops", "TP collective timeout (KVT_TP_TIMEOUT_S overrides; plumbing only)"),
    # ---- engine
    "kvt/engine/padded.py::BUCKET_MIN": ("numerics", "smallest decode bucket (hidden_constants R8)"),
    "kvt/engine/padded.py::LOOKAHEAD": ("numerics", "decode-state tokens past a row's need for the host's one-step lag"),
    "kvt/engine/padded.py::KEY_COPIES": ("numerics", "transient KV copies per key of a batched refill (sizing only)"),
    "kvt/engine/padded.py::REFILL_SHARE": ("numerics", "free-slot share that triggers a batched refill (speed only)"),
    # ---- evals
    "kvt/engine/padded.py::MIN_SCALE": ("numerics", "smallest in-process OOM memory scale of an engine (sizing only)"),
    "kvt/engine/padded.py::POOL_RESERVE": ("numerics", "free bytes a decode-state budget leaves (sizing only)"),
    "kvt/evals/arms.py::BUILD_RANGE": ("numerics", "source tokens per fixed-state mapped build range (sizing only)"),
    "kvt/evals/benches/generation.py::salt 'qmsum-v1'": (
        "definition", "QMSum canonical item order (old loader salt; part of the bench definition)"),
    "kvt/evals/benches/options.py::joiner '\\n\\n'": (
        "definition", "LongBench2 prefill span / LongHealth record split reproduce the old prompt layout"),
    "kvt/evals/benches/reasoning.py::salt 'zebra'": ("definition", "ZebraLogic puzzle pick (old loader salt)"),
    "kvt/evals/benches/reasoning.py::salt 'zebra-items'": ("definition", "ZebraLogic item order (old loader salt)"),
    "kvt/evals/benches/reasoning.py::salt 'math500-v1'": ("definition", "MATH-500 item order (old loader salt)"),
    "kvt/evals/benches/longctx.py::RULER_LENGTHS": (
        "definition", "the three context lengths the pinned RULER set publishes (its file layout)"),
    "kvt/evals/benches/longctx.py::MRCR_FILES": ("definition", "the six parquet files of the pinned openai/mrcr set"),
    "kvt/evals/benches/longctx.py::RULER_MAX_NEW": (
        "definition", "RULER's tokens_to_generate per task family, stored as max_new_tokens of a generated pin "
                      "(the simonjegou schema; the eval's budget is its own budget_first)"),
    "kvt/evals/benches/deveval_build.py::SALT": (
        "definition", "DevEval eval selection order (the legacy gen_deveval salt), recorded in the eval-deveval-v2 pin; "
                      "evals read the pin"),
    "kvt/evals/benches/deveval_build.py::EVAL_N": (
        "definition", "DevEval eval set size (legacy rule), recorded in the eval-deveval-v2 pin; evals read the pin"),
    "kvt/evals/benches/deveval_build.py::PER_REPO": (
        "definition", "DevEval items per repository (legacy rule), recorded in the eval-deveval-v2 pin"),
    "kvt/evals/benches/generation.py::QMSUM_QUERIES_TEST": (
        "check", "row count of the pinned QMSum test split (load refuses a different file)"),
    # ---- data
    "kvt/data/sources.py::joiner '\\n\\n'": (
        "definition", "task:<bench> stage-1 doc = chat head + context + '\\n\\n' (old task corpus layout)"),
    # ---- gen
    "kvt/gen/answers.py::PROMPT_ORDER": ("definition", "name of the one answer-index rule (hashed as index_rule)"),
    "kvt/gen/openrouter.py::ATTEMPTS": ("ops", "transport retries (hidden_constants Q5: errors only)"),
    "kvt/gen/openrouter.py::FATAL_HTTP": ("ops", "HTTP codes never retried (hidden_constants Q5)"),
    "kvt/gen/openrouter.py::SEED_MOD": ("definition", "range of the provider seed field (int32)"),
    # ---- methods
    "kvt/methods/kl_distill.py::ROLLOUT_CHUNK": ("ops", "rollouts per resume save (crash granularity only)"),
    # ---- models
    "kvt/models/placement.py::GB": ("definition", "1e9 bytes: the unit of ModelSpec.weight_gb and --gpus <n>x<GB>"),
    "kvt/models/placement.py::RESERVE": ("ops", "share of each GPU a derived layout leaves free (GPU counts only)"),
    "kvt/models/placement.py::TP_RESERVE": ("ops", "GPU share a TP layout leaves free (GPU counts only)"),
    "kvt/models/placement.py::HEADROOM": ("numerics", "share of available memory no runtime sizer uses (memory only)"),
    "kvt/models/base.py::SDPA_TOL": ("check", "a fused SDPA backend must match math within it, else it is dropped"),
    "kvt/models/gated_delta.py::L2NORM_ROWS": ("definition", "fla's L2-norm autotune length bucket (rows); only picks the warm-up lengths"),
    "kvt/train/memtrace.py::GIB": ("definition", "a unit (memory measurement log lines)"),
    "kvt/models/gated_delta.py::PROBE_TOL": ("check", "a fast gated-delta kernel must match the torch reference within it, else the reference runs"),
    "kvt/models/fp8_grad.py::FP8_MAX_OUT_ELEMS": ("definition", "int32 offset limit of one fp8 kernel call"),
    "kvt/models/fp8_grad.py::E2M1": ("definition", "the 16 FP4 e2m1 code values (OCP MX format)"),
    "kvt/models/fp8_grad.py::FP4_GROUP": ("definition", "values per ue8m0 scale of the packed-FP4 checkpoints"),
    "kvt/models/placement.py::FP4_BYTES": ("definition", "bytes per packed-FP4 parameter (e2m1 + a ue8m0 per 32)"),
    "kvt/models/dsv4.py::MIN_TRANSFORMERS": ("check", "oldest transformers with the DeepSeek-V4 classes"),
    "kvt/models/dsv4_attn.py::ATTN_PIECE_BYTES": ("numerics", "bound on one attention query piece (rows are "
                                                  "independent: float reassociation only)"),
    "kvt/models/dsv4_attn.py::INDEXER_PIECE_BYTES": ("numerics", "bound on one indexer query piece (rows are "
                                                     "independent)"),
    "kvt/models/dsv4_attn.py::LOGIT_PASSES": ("numerics", "cost-model weight choosing between two equal attention "
                                              "paths"),
    "kvt/models/dsv4_attn.py::GATHER_PASSES": ("numerics", "cost-model weight choosing between two equal attention "
                                               "paths"),
    "kvt/models/paged.py::PAGE": ("numerics", "tokens per KV page of a paged decode state (memory layout only)"),
    "kvt/models/paged.py::CHUNK": ("numerics", "tokens per inner step of the paged decode kernel (tiling only)"),
    "kvt/models/paged.py::GROUP_ROWS": ("numerics", "query rows of one shared-prefix decode program (tiling only)"),
    "kvt/models/gqa_decode.py::SCRATCH": ("numerics", "the scratch page id of a paged decode state (storage only)"),
    "kvt/models/gemma4_decode.py::SCRATCH": ("numerics", "the scratch page id of a paged decode state (storage only)"),
    "kvt/models/gqa_decode.py::CASCADE_L2": ("numerics", "shared-prefix kernels only when they save this many L2 sizes"),
    "kvt/models/gqa_decode.py::RECOMPILE_LIMIT": ("numerics", "torch.compile recompile limit of the fused pieces"),
    "kvt/models/mla_absorb.py::FP8_MAX": ("definition", "largest finite float8 e4m3fn magnitude"),
    "kvt/models/mla_dsa.py::MIN_TRANSFORMERS": ("check", "oldest transformers with the needed MLA classes"),
    "kvt/models/rope.py::SELFCHECK_TOKENS": ("check", "prefill length of the RoPE self-check (rope_audit s4)"),
    "kvt/models/rope.py::SELFCHECK_TOL": ("check", "RoPE self-check tolerances (rope_audit s4)"),
    # ---- pipeline
    "kvt/pipeline/dag.py::COST": ("ops", "relative step cost, critical-path ordering only"),
    "kvt/pipeline/dag.py::TIER": ("ops", "step priority tiers, ordering only"),
    "kvt/pipeline/runner.py::TICK_S": ("ops", "runner poll period"),
    "kvt/pipeline/runner.py::EXIT_POLL_S": ("ops", "child-exit check period between runner ticks"),
    "kvt/pipeline/runner.py::OOM_EXIT": ("ops", "exit code of an out-of-memory step"),
    "kvt/pipeline/runner.py::LOG_TAIL_BYTES": ("ops", "log tail scanned for OOM patterns"),
    "kvt/pipeline/status.py::STATUS_EVERY_S": ("ops", "status.json write period"),
    "kvt/pipeline/lease.py::BEAT_S": ("ops", "lease heartbeat period"),
    "kvt/pipeline/lease.py::FRESH_S": ("ops", "lease age that still holds the pod (pod.sh guard)"),
    "kvt/pipeline/wait.py::EXIT_DONE": ("ops", "kvt wait exit code"),
    "kvt/pipeline/wait.py::EXIT_FAILED": ("ops", "kvt wait exit code"),
    "kvt/pipeline/wait.py::EXIT_USAGE": ("ops", "kvt wait exit code"),
    "kvt/pipeline/wait.py::EXIT_DEAD": ("ops", "kvt wait exit code"),
    "kvt/pipeline/wait.py::EXIT_STALL": ("ops", "kvt wait exit code"),
    "kvt/pipeline/wait.py::EXIT_TIMEOUT": ("ops", "kvt wait exit code (timeout(1)'s)"),
    "kvt/pipeline/wait.py::POLL_S": ("ops", "kvt wait poll period"),
    "kvt/pipeline/wait.py::STALL_S": ("ops", "kvt wait default --stall (CLI default)"),
    "kvt/pipeline/wait.py::REPORT_S": ("ops", "kvt wait progress-line period"),
    "kvt/pipeline/wait.py::TAIL_LINES": ("ops", "log lines kvt wait prints on a failure"),
    "kvt/pipeline/status.py::STALE_S": ("ops", "status.json age that marks its runner gone"),
    "kvt/pipeline/status.py::STATUS_COST_X": ("ops", "status.json period as a multiple of its last cost"),
    "kvt/pipeline/status.py::SMI_HUNG_S": ("ops", "nvidia-smi wait that raises a status alert"),
    "kvt/pipeline/status.py::DISK_ALERT_FREE": ("ops", "free-disk fraction that raises a status alert"),
    "kvt/pipeline/status.py::TAIL_BYTES": ("ops", "log tail read for a step's last line"),
    "kvt/pipeline/runner.py::FOREIGN_GB": ("ops", "GPU memory of another process that makes a GPU busy"),
    "kvt/pipeline/runner.py::EXIT_OK": ("ops", "runner exit code"),
    "kvt/pipeline/runner.py::EXIT_FAILED": ("ops", "runner exit code"),
    "kvt/pipeline/runner.py::EXIT_PLAN": ("ops", "runner exit code"),
    "kvt/pipeline/runner.py::EXIT_STOPPED": ("ops", "runner exit code"),
    "kvt/pipeline/runner.py::EXIT_WRITER": ("ops", "runner exit code"),
    "kvt/pipeline/runner.py::TERM_AFTER_S": ("ops", "grace before training steps get SIGTERM on a runner stop"),
    "kvt/pipeline/runner.py::KILL_AFTER_S": ("ops", "grace before SIGKILL on a runner stop"),
    "kvt/pipeline/runner.py::UP_WAIT_S": ("ops", "kvt up wait for the detached runner to plan and claim"),
    "kvt/store/writer.py::TIMEOUT_S": ("ops", "timeout of a claim file operation on durable"),
    "kvt/pipeline/scheduler.py::STARVE_S": ("ops", "starvation guard of big GPU steps"),
    "kvt/pipeline/scheduler.py::TOKEN_CAPS": ("ops", "concurrent io_heavy steps"),
    "kvt/pipeline/scheduler.py::DEFAULT_TOKEN_CAP": ("ops", "concurrent steps per other token"),
    # ---- perf / smoke
    "kvt/perf.py::joiner '\\n\\n'": ("definition", "synthetic perf-bench prompt (timing only, never a result)"),
    "kvt/smoke.py::KL_PASS": ("check", "smoke pass threshold (reports only)"),
    "kvt/smoke.py::AGREE_PASS": ("check", "smoke pass threshold: 30/32 greedy agreement (reports only)"),
    # ---- scoring
    "kvt/scoring/qmsum_judge.py::SUPPORT_PROMPT": (
        "definition", "judge prompt of the scorer version; its sha is recorded as prompt_sha in each score header"),
    "kvt/scoring/workers/math_verify_worker.py::OUTER_TIMEOUT_S": (
        "check", "standalone worker's copy of [scorers.math500].timeout_s; math500.py refuses a mismatch"),
    "kvt/scoring/bcb.py::N_TASKS": ("check", "row count of the pinned BigCodeBench parquet"),
    "kvt/scoring/workers/bcb_worker.py::MAX_AS": ("definition", "BCB sandbox limit, pinned by the harness lock (S11)"),
    "kvt/scoring/workers/bcb_worker.py::MAX_DATA": ("definition", "BCB sandbox limit, pinned by the harness lock"),
    "kvt/scoring/workers/bcb_worker.py::MAX_STACK": ("definition", "BCB sandbox limit, pinned by the harness lock"),
    "kvt/scoring/workers/bcb_worker.py::MIN_TIME": ("definition", "BCB sandbox limit, pinned by the harness lock"),
    "kvt/scoring/workers/bcb_worker.py::GT_TIME": ("definition", "BCB sandbox limit, pinned by the harness lock"),
    "kvt/scoring/workers/bcb_worker.py::OUTER_TIMEOUT_S": (
        "definition", "BCB outer timeout, pinned by the harness lock (S11)"),
    # ---- stats
    "kvt/stats/moments.py::CHUNK_ROWS": ("numerics", "rows per accumulation GEMM (hidden_constants R3)"),
    "kvt/stats/capture.py::CAPTURE_SHARE": ("numerics", "free-memory share a capture prefill chunk may use"),
    "kvt/stats/capture.py::SPLIT_SHARE": ("numerics", "free-memory share of a split source group (memory)"),
    "kvt/methods/ridge.py::SOLVE_GPU_SHARE": ("numerics", "GPU memory share a host-moment solve may take there"),
    "kvt/stats/moments.py::STAGE_BYTES": ("numerics", "fast-moments host staging buffer size (sums bitwise)"),
    "kvt/stats/moments.py::BATCH_SHARE": ("numerics", "GPU share of the K-doc product batch (sums bitwise)"),
    "kvt/stats/moments.py::MAX_BATCH_DOCS": ("numerics", "cap of docs per GPU product batch (sums bitwise)"),
    "kvt/stats/moments.py::ALIGN": ("ops", "byte alignment of staged moment copies"),
    "kvt/stats/moments.py::COMM_BYTES": ("ops", "bytes per moment gather message (TP / sharded sums)"),
    "kvt/stats/moments.py::PRODUCT_BLOCK_BYTES": ("numerics", "bytes per accumulation product block"),
    # ---- store
    "kvt/store/atomic.py::CHUNK": ("ops", "bytes per read() of the robust reader"),
    "kvt/store/sync.py::PROBE_TIMEOUT_S": ("ops", "durable-volume probe timeout"),
    # ---- train
    "kvt/train/batching.py::MIN_MAP_CHUNK": ("numerics", "fewest prefix tokens per map chunk (speed only)"),
    "kvt/train/loss_terms.py::TOPK_EPS": ("definition", "loss epsilon (hidden_constants H12)"),
    "kvt/train/loss_terms.py::REL_MSE_EPS": ("definition", "loss epsilon (hidden_constants H12)"),
    "kvt/train/loss_terms.py::PROB_FLOOR": ("definition", "loss epsilon (hidden_constants H12)"),
    "kvt/train/teacher.py::GiB": ("definition", "unit"),
    "kvt/train/teacher.py::MAX_WRITES": ("ops", "teacher memo disk writes in flight (memory bound only)"),
}
