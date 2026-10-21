# KVT cleanup and unification: final design (synthesis)

**Base and status.** This starts from the *adapter-first* skeleton: methods as plug-ins, a `Loaded` model with a bound adapter, `from_slots(frozen=)`, moment groups derived from routing, method presets, and named OpenRouter endpoints. Grafted onto it:
- from *config-first*: per-file model configs, `extends`, `identity()`, split capabilities, phase-1 stubs, a contract-test fixture, and the untracked-files warning;
- from *risk-first*: map dtype in the result key, a bitwise plot-table migration gate, a FakeAdapter, the canonical k rule, OpenRouter leases, and same-venv GLM parity.

It fixes every error the judges found. This is a plan only; nothing in the repo was changed.

**Claims I checked against the code:**
- `select_k.py:1-17` is the canonical NLL rule, with attention-output cosine as the tie-break.
- `mapper.py:975-985` casts `weights/x_mean/y_mean` to the runtime dtype, so today's eval applies the map in bf16.
- The `reasoning:` branch of `distill.py:1298-1316` never reads `doc_overlap`. It matters only in corpus mode (`distill.py:1321`, `attn_calib.py:75`).
- `rwridge.py:1-20` uses per-head weighted means and needs only post-`q_norm` queries plus RoPE'd keys.
- The HeteroFold correction is the output-side `y0 + (y0·B)·G` (`attn_calib.py:1-20`).
- `reason_ci.BOOT_SEED=0`.
- `research/kv-transfer/.venv` exists.
- `weights/G2n8sup1k.safetensors` (2.4 GB) is untracked.
- The 1013 plot's control bars are **FT distill-8B and FT gold** (`plot_1013_p1.py` docstring), so gold targets must survive.
- The 1013 task maps use `token_cap 6553600`, `stride 1`, `trace_tokens 1024` and `kv_nu 2` (`sweeps/1013_task_zebralogic_*.json`).

---

## 1. Package layout

```
pyproject.toml uv.lock     one uv project at the root: torch 2.9.1 (cu128), transformers==5.20.1, accelerate,
                           safetensors, httpx, numpy, matplotlib (pins copied from the GLM pod venv); extra "scorers"
kvt/
  __init__.py __main__.py cli.py   kvt run|status|stop|step|answers|fit|eval|score|plot|push|restore|smoke|migrate
  paths.py                 the ONLY reader of KVT_DURABLE / KVT_HOT; every artifact path function
  config/
    schema.py              every frozen dataclass (ModelSpec, PairConfig, MethodConfig + sub-configs, EvalSpec,
                           PipelineConfig, SpeedConfig); unknown TOML keys rejected
    load.py                TOML -> dataclasses; `extends`; dotted overrides; canonical JSON
    keys.py                identity(), answers_key, stats_key, run_key, result_key, score_key, step_key
  store/
    atomic.py              geesefs-robust reads, atomic local writes, .sha256 sidecars (from artifacts.py)
    rowlog.py              append-only JSONL + header; tolerant reader; dedup by id; flush on SIGTERM
    checkpoint.py          Checkpoint(job_key): atomic tensors+state, A/B slots
    sync.py                push/restore: single writer, local ledger, never deletes
    lease.py               durable WRITER lease and shared-step leases (written only by the push thread)
  models/
    base.py                ModelSpec use-site types: Slot, RopeSpec, CacheSpec, Placement, Capability,
                           ModelAdapter ABC, CapabilityError, chunked_prefill, routing()
    registry.py            configs/models/*.toml -> ModelSpec; ADAPTERS; load(spec, placement)
    rope.py                RotaryCodec strip/apply: half-split, interleaved, partial, yarn attention_scaling
    chat.py                chat formats as data: qwen3, mistral3, ernie4_5, glm4_flash, glm5(effort)
    placement.py           meta-init byte-balanced contiguous device maps; sync_all (one copy, not three)
    gqa.py                 GqaAdapter: Qwen3, Ministral3 / Mistral-Medium-3.5 (tf5 native), ERNIE-4.5
    fp8_dequant.py         block/tensor-scale FP8 -> bf16 at load (Mistral)
    mla_dsa.py             MlaDsaAdapter: GLM-4.7-Flash, GLM-5.3 (rope_k / latent / index slots)
    mla_absorb.py          absorbed-MLA decode attention
    fp8_grad.py            fp8_input_grads (+ experts backward), FP8 row chunking (GLM-5.3 kept FP8)
  engine/
    base.py                Sampling, item_seed, per-item uniform streams, pick (bit-compatible with reason.py)
    ring.py                StaticCache ring continuous batching + CUDA graphs (GQA, single device)
    padded.py              left-padded continuous batching on adapter decode state (MLA, multi-device)
  data/
    base.py                Example, DocSet, PromptSet types
    corpora.py             stage-1 doc sets: generic-mix-v1, task:<bench> (natural length, token cap)
    prompts.py             generic-selfstudy-v1 rows and per-row thinking flags
    examples.py            Example builders: selfstudy | traces | corpus (exact old layouts)
    tokcache.py            token-count cache
  gen/
    base.py                GenRequest, GenResult, Generator protocol, BackendId
    local.py               local HF generator over engine/* (optional prefix provider for mapped arms)
    openrouter.py          pinned slug/provider/quant, no fallbacks, served-slug drift refusal, rate limit
    answers.py             answer sets: key, format, per-row resume, extend
    parity.py              ~20-item local-vs-OpenRouter report (never blocks)
  stats/
    base.py                FeatureGroup, GroupMoments, Moments, CaptureSet protocol
    capture.py             streaming paired per-doc slot capture (both models resident), per stride
    moments.py             MomentAccumulator (fp64, nu-free, checkpointable; weighted variant)
  maps/
    artifact.py            SlotMap kvt-slotmap-v1: save/load/digest/apply (eval and train share the math)
    trainable.py           TrainableMap: frozen SlotMap + adapter (lowrank | mlp | full); fold()
  methods/
    base.py                Stage1 / Stage2 protocols, contexts, registries, check_capabilities
    ridge.py               SPD solve, single-source R², relative-depth bands
    select_k.py            CANONICAL k selection (NLL, then attention-output cosine, then time, then k); resumable per (k, doc)
    nrmse.py               held-out NRMSE diagnostic (stride-1 re-prefill, resumable per doc)
    reldepth_ridge.py      Stage1 relative-depth ridge (KVLingo stage 1); per-slot intercept none|fit|auto
    topk_ridge.py          Stage1 top-k R² ridge, k grid -> select_k
    recolor.py             Stage1 moment-matched Recolor on {π-4, π, π+4}
    rwridge.py             Stage1 retrieval-weighted ridge (captures + ATTENTION_SCORES) -> select_k
    kl_distill.py          Stage2 KVLingo learner
    attn_calib.py          Stage2 HeteroFold output-side rank-r calibration (ATTENTION_OUTPUT)
  train/
    base.py                Batch, StudentOut, TeacherOut, TeacherMemo protocol
    loop.py                the one optimizer loop: order, schedule, held-out checks, early stop, checkpoint/resume, stop file
    batching.py            padded doc batches + batched source prefill
    teacher.py             teacher-logit memo GPU -> host -> hot disk; persisted held-out teachers
    losses.py              compute_loss(LossConfig, ...)
  controls/finetune.py     A+LoRA (KL, task-matched) and A+FT (full|lora, CE [+KD], targets gold|traces)
  evals/
    base.py                EvalSpec (resolved), ArmId, ResultRow schema
    benches/               the kept loaders only (§6)
    protocol.py            prompt building (decoding model's chat format, seq_prefix), ctx/question split
    arms.py                native | qonly | mapped | control prefix construction (adapter-generic)
    choice.py              letters argmax / option-text NLL (local only)
    generate.py            first pass + out-of-budget retry, sharding
    run.py                 eval step: (EvalSpec, arm, n) -> RowLog
  scoring/                 base.py letter.py deveval.py bcb.py math500.py qmsum_judge.py workers/ harness/
  analysis/
    results.py             the one reader: exact path from config, merge retry rows, doc clusters
    stats.py               ClusterBoot (bit-compatible with reason_ci), paired diffs
    plot.py                one config-driven plot (pair | ladder)
  pipeline/
    base.py                Step protocol, Resources
    dag.py scheduler.py ledger.py runner.py    DAG build, GPU-slot scheduling, sqlite leases, retries
    steps.py               step bodies: answers, stats, fit, natives, eval, score, plot, control
  fit.py                   stage1 -> stage2 -> save SlotMap + record
  smoke.py                 GPU smokes per pair / model
  migrate/                 one-time converters + verifiers (deleted after sign-off)
configs/  models/*.toml  openrouter.toml  evals.toml  methods/*.toml  pairs/*.toml  pipelines/*.toml
scripts/  pod_setup.sh  env.sh  watch.sh
tests/    fixtures/tiny_models.py  fakes/fake_adapter.py  contract/  <area>/  golden/  e2e/
README.md CLAUDE.md METHODS.md BENCHMARKS.md   reports/   scratchpads/ (pruned)
```

**Old → new** (D = delete; anything deleted stays reproducible from the tag)

| old | new |
|---|---|
| `runconfig`, `sweeps`, `legacy_ids`, `index` | `config/*`; legacy ids and the index D |
| `registry` (pins, `CUSTOM_LOADERS`), `modeling`, `arch`, `device`, `rope` | `models/{registry,base,rope}`, `configs/models/`; glm4 entries, dead pins and `fusion.DUAL` D |
| `chat` | `models/chat` (GLM4 / GLM4_0414 and sniffing D) |
| `mistral3` | mostly D (tf5 native `ministral3`); placement → `models/placement`; dequant → `models/fp8_dequant` |
| `glm5`, `glm5_absorb`, `fp8_grad` | `models/mla_dsa`, `models/mla_absorb`, `models/fp8_grad`; generate → `engine/padded` |
| `glm5_map` | moments → `stats/`; solve and intercept → `methods/reldepth_ridge`; loop and batching → `train/`; policy → `gen/answers`; rest D |
| `glm` (untracked), `test_arch_glm` | D (Q1) |
| `learn`, `learn_stream` | `fit.py`; learn_stream D |
| `mapper`, `map_fused`, `cache_adapter`, `layer_selection`, `ridge` | `maps/artifact`, `methods/{ridge,topk_ridge}`; packed runtime, map_fused and negative controls D |
| `select_k` | `methods/select_k` + `methods/nrmse` |
| `suffstats`, `capstore`, `basecache`, `calibration` | `stats/*`, `data/corpora`; capstore D (streaming); base cache becomes `stats/` + `maps/` |
| `moment_match` + `mapper.fit_heterofold*` | `methods/recolor` |
| `attn_calib`, `rwridge` | `methods/attn_calib`, `methods/rwridge` |
| `distill`, `early_stop`, `teachercache` | `methods/kl_distill`, `train/*`, `maps/trainable`, `data/examples`; fusion knobs D |
| `reason_distill`, `task_stage2`, `task_corpus`, `taskdata` | `data/{examples,corpora}` (traces kind), `evals/benches` (task splits) |
| `task_configs`, `fusion` | D |
| `reason_sft`, `sft_small`, `lora_native` | `controls/finetune` |
| `deveval_aug`, `gold_traces` | gold targets → `controls/finetune`; the rest D (Q12) |
| `reason`, `decode`, `arm` | `engine/*`, `evals/{generate,protocol,arms}`; the MODEL_BYTES/GPUS tables are derived instead |
| `reason_benches`, `benchmarks/*`, `evaluate_benchmark`, `cache`, `evaluate` | `evals/*`, `analysis/stats` (`bootstrap_ci`); benches outside §6 D |
| `gen_{deveval,bcb,math500,qmsum}`, `gen_*_think` | `scoring/*` + loaders; shims D |
| `reasoning_corpus`, `generic_data`, `domain`, `tokcache` | readers → `data/`; builders Q16 |
| `store`, `artifacts`, `resume` | `store/*`, `config/keys` |
| `analysis` | `analysis/results` |
| `evalmatched`, `fineweb_long`, `qa_onpolicy`, `zebra_synth`, `ctab_gen`, `reason_copytest`, `evaluate_lm`, `frontier`, `plot`, `results`, `tables`, `runs`, `data` | D (LongHealth folds move into its loader) |
| `timing`, `latency` | D (Q15) |
| tools `gen_policy_answers`, `policy_answers_manifest`, `truncate_policy_store`, `or_native`, `native_eval` | `gen/*`, `evals/run` |
| tools `plot_1013_p1`, `plot_receiver_ladder`, `plot_1018_mistral`, `receiver_sweep_table`, `reason_ci`, `sweep1013_report`, `sweep1006` (used pieces), `gen_analyze`, `chance_levels`, `bench_plot.arm_label` | `analysis/*` |
| tools `qmsum_score`, `bcb_worker`, `math_verify_worker`, harness `.sh` | `scoring/*` |
| tools `*_smoke.py`, `receiver_compat_check` | `smoke.py` |
| tools `qmulti`, every pod kit, `worker.sh`, `sync_*`, waiter chains, `.rs1017/`, `.rs1018/`, `scratchpads/glm_pod` | `pipeline/*` + 3 scripts |
| everything else in tools/; `research/`, `results/`, `launch_1/`, `graphs/`, `svg/`, `demos/`, `paper/`, `archive/`, `ops/`, `subprompt_routing/`, top-level `benchmarks/` and `configs/`, Aug–Sep `.md`, `STARTUP.md`, `sweeps/`, dead tests, `pytest.ini`, `conftest.py` | D. Live sweeps (`1017_receiver_sup1k`, `1018_glm5_sup1k*`, `1013_task_*`, the Mistral rcs fetched from `/workspace`) become method presets. `instructions/` and `docs/`: Q17 |

---

## 2. Core interfaces (frozen in phase 1)

### 2.1 ModelSpec: `configs/models/<name>.toml`, one file per model

```python
@dataclass(frozen=True)
class ModelSpec:
    name: str                               # "qwen3-8b", "glm5.3"
    hf_id: str; revision: str
    adapter: Literal["gqa", "mla_dsa"]
    tokenizer: str                          # ModelSpec name whose tokenizer files are used
    chat: str; chat_options: Mapping[str, str]          # {"effort": "high"}
    thinking: Literal["toggle", "always", "never"]
    seq_prefix: tuple[str, ...]             # () | ("<s>",) | ("[gMASK]", "<sop>"): EVERY sequence (stage 1, 2, eval)
    weights: Literal["bf16", "fp8_dequant", "fp8_native"]
    skip_modules: tuple[str, ...] = ()      # vision tower etc.
    context_max: int = 32768
    geometry: Mapping[str, int] = {}        # asserted at load
    gpus: int = 1                           # default receiver GPU count   (not identity)
    prefill_chunk: int | None = None        # speed                        (not identity)
    def identity(self) -> dict: ...         # hf_id, revision, tokenizer revision, chat, chat_options, seq_prefix, weights
```

BOS becomes a model property. `BaseFit.bos`, `--bos` and the `_bos` bench/cache names go away.

### 2.2 Slots, CacheSpec, Placement

```python
@dataclass(frozen=True)
class RopeSpec: convention: Literal["half", "interleaved"]; rotary_dim: int; theta: float; scaling: dict | None; attention_scaling: float
@dataclass(frozen=True)
class Slot:
    name: str            # GQA "k","v"   MLA "rope_k"(64, rope), "latent"(512), "index"(128, partial rope)
    width: int           # GQA: n_kv*head_dim
    heads: int           # head blocks inside width (GQA n_kv; MLA 1)
    rope: RopeSpec | None
    layers: tuple[int, ...]       # GLM-5.3 index: 21 layers
    trainable: bool = True        # stage-2 adapters attach here (index: False)
@dataclass(frozen=True)
class CacheSpec:
    n_layers: int; slots: tuple[Slot, ...]
    def bytes_per_token(self, dtype_bytes: int = 2) -> int: ...
Slots = dict[str, list[Tensor | None]]       # slot -> per layer [B, T, width], RoPE-free

def routing(src: CacheSpec, tgt: CacheSpec, src_kind: str, tgt_kind: str) -> dict[str, tuple[str, ...]]:
    """target slot -> source slots read. gqa->gqa: k<-k, v<-v. mla_dsa->mla_dsa: rope_k<-(rope_k,latent),
    latent<-(rope_k,latent), index<-(rope_k,latent). Cross-family pairs: NotImplementedError at DAG build."""

@dataclass(frozen=True)
class Placement:
    devices: tuple[str, ...]          # absolute inside the step's CUDA_VISIBLE_DEVICES
    first_share: float = 1.0          # devices[0] share when it also holds the source + map
def device_map(spec: ModelSpec, p: Placement) -> dict[str, str]   # meta-init, per-layer param bytes, contiguous blocks
```

The GLM routing matches the joint `[key|latent]` design in `glm5_map.py:186`. The implementer must confirm from the code whether rope_k and latent read the joint group or only themselves. Moment groups (§2.5) follow from routing either way.

### 2.3 ModelAdapter

There is one adapter class per architecture family. An instance is bound to one loaded model. Capability checks are classmethods, so they run on CPU before any load.

```python
class Capability(enum.Flag):
    NONE = 0
    ATTENTION_OUTPUT = enum.auto()   # differentiable native Q, P*, V*, W_O, O* at chosen positions (HeteroFold)
    ATTENTION_SCORES = enum.auto()   # attention mass per (layer, head-block, key) at sampled queries (rwridge)

class ModelAdapter(ABC):
    capabilities: ClassVar[Capability]
    engine: ClassVar[Literal["ring", "padded"]]
    spec: ModelSpec; model: nn.Module; tok: PreTrainedTokenizerBase
    cache: CacheSpec; placement: Placement; layer_devices: tuple[torch.device, ...]

    @classmethod
    @abstractmethod
    def cache_spec_for(cls, hf_config) -> CacheSpec: ...
    @classmethod
    @abstractmethod
    def load(cls, spec: ModelSpec, placement: Placement, *, train: bool = False) -> "ModelAdapter": ...
    @abstractmethod
    def prefill(self, ids, *, cache=None, attention_mask=None, position_ids=None,
                logits_to_keep: int = 1) -> tuple[Tensor, Any]: ...   # chunked when spec.prefill_chunk
    @abstractmethod
    def forward(self, ids, cache, *, position_ids, attention_mask=None,
                logits_to_keep: int | slice = 1, hidden_layers: Sequence[int] = ()) -> "ForwardOut": ...
    @abstractmethod
    def to_slots(self, cache, *, stride: int = 1) -> Slots: ...
    @abstractmethod
    def from_slots(self, slots: Slots, *, positions: Tensor, dtype: torch.dtype, frozen: bool) -> Any:
        """Re-apply RoPE, cast, place each layer on its device. frozen=True: grad-carrying immutable prefix
        extended without copying (replaces distill.prefix_cache and glm5_map.frozen_cache)."""
    @abstractmethod
    def new_decode_state(self, slots: int, length: int) -> "DecodeState": ...
    def decoder_layers(self) -> list[nn.Module]: ...
    def grad_context(self) -> ContextManager: ...          # fp8_input_grads for fp8_native, else nullcontext
    def o_proj_inputs(self, ids, cache, layers) -> list[Tensor]:
        """Last-position o_proj inputs via forward-pre-hooks. Every adapter has this; select_k uses it
        for its secondary key. Not a capability."""
    def attention_probe(self, ids, layers, q_positions) -> "AttnProbe":     # ATTENTION_OUTPUT
        raise CapabilityError(type(self), Capability.ATTENTION_OUTPUT)
    def attention_mass(self, ids, *, query_every, min_gap, sinks, stride) -> Tensor:   # ATTENTION_SCORES, [L, heads, T]
        raise CapabilityError(type(self), Capability.ATTENTION_SCORES)
```

- **`GqaAdapter`** has both capabilities.
  - It reads the RoPE convention, partial dims, yarn scaling and k_norm from the HF config.
  - Mistral loads text-only with `skip_modules` and goes through `fp8_dequant`.
  - An unknown `model_type` is a hard error.
- **`MlaDsaAdapter`** has `ATTENTION_SCORES` only.
  - Scores come from absorbed queries. The latent is shared by all heads, so the mass is summed into one row per layer (`heads=1`). This is new code with no reference (Q6).
  - It also owns: chunked prefill, RowCache and indexer bookkeeping, the FP8 config fix-up, row chunking, the static MLA decode state, and the `transformers>=5.15` assertion.
  - GLM slot names are fixed: today "value" is the latent and "key" is the rope key.

### 2.4 Map artifact `kvt-slotmap-v1`: one format, one apply formula

```python
@dataclass(frozen=True)
class SlotLayerMap:
    target_layer: int; target_slot: str
    inputs: tuple[tuple[int, str], ...]   # (source layer, source slot), concat order
    W: Tensor                             # [d_in, d_out] fp32; GQA head blocks concatenated along out
    x_mean: Tensor | None                 # [G, d_in], G in {1, heads}: out block g uses x_mean[g] (rwridge G=heads)
    y_mean: Tensor | None                 # [d_out]; also carries the GLM index intercept (x_mean None)
    mlp: tuple[Tensor, Tensor, Tensor] | None   # (up, b1, down) residual, adapter="mlp" only
@dataclass(frozen=True)
class SlotMap:
    source: dict; receiver: dict          # ModelSpec.identity()
    layers: tuple[SlotLayerMap, ...]
    meta: dict                            # method, run_key, records, curves, provenance: NOT digested
    def digest(self) -> str: ...          # sha256(format, identities, structure, fp32 tensor bytes)
    def apply(self, src: Slots, *, dtype: torch.dtype) -> Slots:
        """y = (x - x_mean[g]) @ W[:, block g] + y_mean (+ mlp(x)), computed in `dtype`.
        Eval: dtype = EvalSpec map_dtype (default bf16, matching mapper.py:983 today)."""
    def save(self, path: Path) -> None: ...
    @staticmethod
    def load(path: Path, device: str = "cpu") -> "SlotMap": ...

class TrainableMap(nn.Module):            # maps/trainable.py
    def __init__(self, base: SlotMap, cfg: "AdapterConfig", slots: Iterable[str]): ...
    def forward(self, src: Slots) -> Slots: ...    # fp32, differentiable
    def fold(self) -> SlotMap: ...                 # lowrank/full folded into W; mlp kept as residual
```

**Why this formula.** The centered `(x − x_mean)·W + y_mean` form is kept on purpose instead of folding means into a bias. Bf16 apply then reproduces today's arithmetic exactly, so migrated rows stay comparable. It also avoids bf16 cancellation between `x·W` and `x_mean·W`.

**Every old format converts without changing the math:**
- per-head `LinearHeadMap`: concatenate heads; `G=heads` only when the per-head x_means differ (rwridge);
- uncentered KVLingo: W is byte-identical;
- Recolor + calibration `coef(I+BG)`, `y_mean(I+BG)`;
- `Glm5Map` + index bias.

**Paths.** Training uses `TrainableMap.forward` (fp32) then `from_slots(frozen=True)`. Eval uses `SlotMap.apply(dtype=map_dtype)` then `from_slots(frozen=False)`.

### 2.5 Method plug-ins

```python
@dataclass(frozen=True)
class FeatureGroup: name: str; slots: tuple[str, ...]; layers: tuple[int, ...]; width: int
@dataclass
class GroupMoments:
    n: int; G: Tensor; xs: Tensor                 # sum x x^T, sum x over all source layers of the group (fp64)
    C: dict[str, Tensor]; ys: dict[str, Tensor]   # per target slot: sum x y^T, sum y
    yy_diag: dict[str, Tensor]                    # per target slot, per layer
    yy_block: dict[str, Tensor] | None            # per target layer [Lt, w, w] (Recolor; target_cov)
@dataclass
class Moments: groups: dict[str, GroupMoments]; docs_sha: str; stride: int

def feature_groups(routing) -> tuple[FeatureGroup, ...]
    # union-find over source slots co-read by one target: GQA {k},{v}; MLA {rope_k, latent}

@dataclass
class Stage1Context:
    pair: "PairConfig"; src: CacheSpec; tgt: CacheSpec; routing: dict
    moments: Callable[[], Moments]                 # lazy: restored from stats/ or computed (resumable)
    heldout_docs: "DocSet"
    captures: Callable[[], "CaptureSet"]           # lazy; rwridge only (hot)
    models: Callable[[], tuple[ModelAdapter, ModelAdapter]]   # lazy; select_k, nrmse, rwridge
    ckpt: "Checkpoint"; speed: "SpeedConfig"; log: Callable[[str], None]

class Stage1(Protocol):
    kind: ClassVar[str]          # reldepth_ridge | topk_ridge | recolor | rwridge
    Config: ClassVar[type]
    requires: ClassVar[Capability]           # rwridge: ATTENTION_SCORES; others NONE
    stats: ClassVar[Literal["moments", "captures"]]
    target_cov: ClassVar[bool]               # recolor: True
    def fit(self, cfg, ctx: Stage1Context) -> tuple[SlotMap, dict]: ...   # record: k decision, NRMSE

@dataclass
class Stage2Context:
    src: ModelAdapter; tgt: ModelAdapter; data: "Stage2Data"; teacher: "TeacherMemo"
    ckpt: "Checkpoint"; speed: "SpeedConfig"; log: Callable[[str], None]

class Stage2(Protocol):
    kind: ClassVar[str]          # kl_distill | attn_calib
    Config: ClassVar[type]
    requires: ClassVar[Capability]           # attn_calib: ATTENTION_OUTPUT
    def train(self, cfg, base: SlotMap, ctx: Stage2Context) -> tuple[SlotMap, dict]: ...

def check_capabilities(m: "MethodConfig", src: type[ModelAdapter], tgt: type[ModelAdapter]) -> None
    # runs at DAG build (CPU): "attn_calib requires ATTENTION_OUTPUT; MlaDsaAdapter (glm5.3) lacks it"
```

- **topk_ridge and rwridge** fit k∈{1,2,4} and call `select_k.select(candidates, ctx)`. That is the canonical CLAUDE rule 3, resumable per (k, doc). NRMSE is diagnostic only. It keeps the per-doc stride-1 re-prefill (`methods/nrmse.py`), which also decides the GLM index `intercept="auto"` exactly as `glm5_map.py:244`.
- **Recolor** needs only moments with `target_cov`, so as a standalone stage 1 it is legal on MLA. The `heterofold` preset still fails fast on MLA through `attn_calib` (Q5).
- **Presets** in `configs/methods/`:
  - `kvlingo` = reldepth_ridge + kl_distill
  - `heterofold` = recolor + attn_calib
  - `ridge` = topk_ridge
  - `rwridge` = rwridge
  - each has a `-task` variant
  - Any stage-1 × stage-2 combination is valid if capabilities pass ("slide in recolor": `stage1.kind="recolor"` under kl_distill).
- **`attn_calib`** keeps its own output-side `y0 + (y0·B)·G` parameterisation and its own config. It is not folded into the generic lowrank trainer. It reuses `train/loop.py` (schedule, early stop, checkpoint) and the shared held-out KL evaluator.

### 2.6 Stage-2 sub-configs (all hashed)

```python
@dataclass(frozen=True)
class SelfStudyData:  kind: Literal["selfstudy"]; prompts: str          # "generic-selfstudy-v1"
                      n_train: int; n_heldout: int; context_len: int
@dataclass(frozen=True)
class TraceData:      kind: Literal["traces"]; task: str                # receiver's eval-protocol rows on task:<bench>:train/val
                      n_train: int; n_heldout: int; context_len: int
@dataclass(frozen=True)
class CorpusData:     kind: Literal["corpus"]; corpus: str; n_train: int; n_heldout: int; context_len: int
                      doc_overlap: Literal["exclude", "allow"]           # vs stage-1 docs; only here
                      prefix_mix: tuple[int, ...] = (); pair_shuffle: Literal["none", "cross_doc"] = "none"
DataConfig = SelfStudyData | TraceData | CorpusData

@dataclass(frozen=True)
class ContinuationConfig:                          # selfstudy / traces (corpus continues the doc)
    source: Literal["stored", "student"] = "stored"     # stored = answer set / traces; student = on-policy rollouts
    mode: Literal["natural", "fixed"] = "natural"; length: int = 1024     # traces: length = trace_tokens
@dataclass(frozen=True)
class AdapterConfig:  kind: Literal["lowrank", "mlp", "full"] = "lowrank"; rank: int = 16; hidden: int = 0
                      init_std: float = 0.02; alpha: float | None = None; train_means: bool = False
@dataclass(frozen=True)
class LossConfig:     kl: float = 1.0; divergence: Literal["forward", "reverse"] = "forward"
                      teacher_topk: int | None = None
                      attn_out: float = 0.0; attn_map: float = 0.0; hidden: float = 0.0; layer_every: int = 1
@dataclass(frozen=True)
class OptimConfig:    steps: int; eff_batch: int; lr: float; schedule: Literal["constant", "cosine"]
                      warmup_frac: float; weight_decay: float; grad_clip: float
@dataclass(frozen=True)
class StopConfig:     rule: Literal["early_stop", "fixed_best"]; eval_every: int; patience: int; min_delta: float = 0.0
@dataclass(frozen=True)
class KLDistillConfig: kind: Literal["kl_distill"]; data: DataConfig; cont: ContinuationConfig
                       adapter: AdapterConfig; loss: LossConfig; optim: OptimConfig; stop: StopConfig
@dataclass(frozen=True)
class AttnCalibConfig: kind: Literal["attn_calib"]; data: DataConfig; rank: int; epochs: int; item_views: int
                       tail_window: int; lr: float; weight_decay: float; grad_clip: float; init_std: float
                       warmup_frac: float; key_kl_weight: float; key_out_weight: float; value_eps: float
                       es_continuation: int; stop: StopConfig

@dataclass(frozen=True)
class Example:
    id: str; prefix: tuple[int, ...]          # source-prefilled, mapped
    cont: tuple[int, ...]                     # receiver-native, teacher-forced, supervised
    thinking: bool | None

def compute_loss(cfg: LossConfig, student: "StudentOut", teacher: "TeacherOut", mask: Tensor) -> tuple[Tensor, dict]
# checkpoint selection always uses held-out forward KL
```

- **Switching generic ↔ task** is one table: `stage2.data = {kind="selfstudy",...}` vs `{kind="traces", task="zebralogic",...}`, plus `stage1.docs`. `data/examples.py` reproduces the old layouts exactly:
  - selfstudy: `reasoning_corpus.distill_docs(layout="chat")`;
  - traces: the `reason_distill.build_docs` context/question split, KL over question+trace;
  - corpus: FineWeb-style next tokens.

  The CPU test compares token ids against `~/kvt_ref` on a fixture slice.
- **`doc_overlap`.** It exists only on CorpusData, the one path that reads it. Selfstudy and traces have no such field; for selfstudy that matches today's behaviour (the canonical sup1k "allow" is a no-op there).
- **Dropped:**
  - the fusion knobs (`teacher`, `anchor_alpha`, `cw_eps`, `decoder_lora_rank`, `split_at_context`, `freeze_map`, `adapter_skip`);
  - every field whose value is the default in every kept recipe and that no kept plot varies. The phase-1 agent writes the full list and critic #1 checks it. Known: `draw_len`, `chat_layout=transcript`, `continuation=repeat`, `heldout_source`, `min_response`, `trace_target=8b_filt`, `key_renorm`, J0/J1 prefill-LoRA (Q13).

**Non-hashed speed** (all `"auto"`, sized from free memory, exact up to float/GPU noise): `train_batch`, `heldout_batch`, `teacher_memo_gb`, `teacher_memo_gpu_gb`, `heldout_src_cache`, `recompute`, `prefill_chunk`, `moments_checkpoint_docs=20`, `capture_docs_per_forward`, `eval_batch`, `ring_slots`.

### 2.7 Generator backends and policy answers

```python
@dataclass(frozen=True)
class BackendId:
    kind: Literal["hf", "openrouter"]; endpoint: str | None   # configs/openrouter.toml name
    def identity(self) -> dict: ...                           # hf: {} ; openrouter: {slug, provider, quantization, reasoning}
@dataclass(frozen=True)
class GenRequest:
    row_id: str; prompt_ids: tuple[int, ...]; messages: tuple[dict, ...] | None   # OpenRouter re-encodes to prompt_ids (asserted)
    thinking: bool; max_new: int; sampling: "Sampling"; seed: int; stop_ids: frozenset[int]
    prefix: "PrefixProvider | None" = None      # local only (mapped/native document prefix)
@dataclass(frozen=True)
class GenResult:
    row_id: str; ids: tuple[int, ...]; text: str; finish: Literal["stop", "length", "error"]
    prompt_tokens: int; gen_tokens: int; served: Mapping[str, str]   # hf: {rev, gpu, tf, torch}; OR: {slug(dated), provider, quant}
class Generator(Protocol):
    backend: BackendId
    def run(self, reqs: Iterable[GenRequest], sink: Callable[[GenResult], None], *, done: set[str]) -> None: ...
def make_generator(spec: ModelSpec, backend: BackendId, *, placement: Placement | None, speed: "SpeedConfig") -> Generator
```

- **OpenRouter.**
  - `configs/openrouter.toml` names endpoints, e.g. `glm5.3-zai-fp8 = {model="glm5.3", slug="z-ai/glm-5.3", provider="z-ai", quantization="fp8", reasoning={effort="high"}}`.
  - Requests send `allow_fallbacks=false`, and the quantization is checked against `/endpoints` before a run.
  - The served dated slug and provider are pinned in the RowLog header from the first row. A different row raises `ServedDrift` and the step fails.
  - Returned text is re-tokenised with the receiver tokenizer.
  - Choice-mode evals with an OpenRouter backend are rejected at DAG build (no logprobs).
  - The QMSum judge (Gemini 2.5 Flash, pinned endpoint) uses the same class.
- **Answer sets** use one format for every pair and backend: `policy/<receiver>/<answers_key>/{header.json, rows.jsonl, _raw/}`.
  - Header: receiver identity, prompt set id+sha, cap, sampling per thinking mode, seed rule `item_seed(0,row)`, thinking rule (from `ModelSpec.thinking`: toggle → per-row flags of the prompt set; always/never), chat format+options, `BackendId.identity()`.
  - `answers_key` = hash of the header. **Row count is excluded**, so a set can be extended.
  - Row: `{row, prompt_sha, thinking, ids, text, finish, served}`.
  - The key is per receiver; prefill tokenizer ids never enter it.
- **Parity.** `kvt answers parity --model M --n 20` teacher-forces OpenRouter text through local HF and compares per-token NLL with local samples, plus prompt-token agreement. It writes a report and never blocks.

---

## 3. Config schema

There are five TOML kinds: model (one file each), pair, method preset, eval registry, and pipeline, plus `openrouter.toml`.

**Hashed into `run_key`:**
- the resolved method (stage 1 + stage 2, every field);
- `seed`;
- the source and receiver `identity()`;
- the stage-1 doc-set sha;
- `answers_key`, or the trace result keys.

**Never hashed:** `[speed]`, `[layout]`, Placement, `screen_n`, shard counts, retries, paths.

One hash rule: sha256 of the canonical JSON of the resolved dataclass (16 hex chars). There is no `_HASH_IF_SET`, no `store_tag`, no legacy ids.

**Method preset** (pair-agnostic; the values are today's `rc-8660e1807241` from `sweeps/1017_receiver_sup1k.json`):

```toml
# configs/methods/kvlingo.toml
seed = 0
[stage1]
kind = "reldepth_ridge"
nu = 8
lam = 0.01
center = false
intercept = { "*" = "none" }
[stage1.docs]
set = "generic-mix-v1"
n_train = 200
n_select = 32
context_len = 32768
stride = 16
scan_limit = 160000
[stage2]
kind = "kl_distill"
data = { kind = "selfstudy", prompts = "generic-selfstudy-v1", n_train = 1280, n_heldout = 100, context_len = 9216 }
cont = { source = "stored", mode = "natural", length = 1024 }
adapter = { kind = "lowrank", rank = 16, init_std = 0.02 }
loss = { kl = 1.0 }
optim = { steps = 640, eff_batch = 8, lr = 3e-4, schedule = "constant", warmup_frac = 0.05, weight_decay = 0.0, grad_clip = 1.0 }
stop = { rule = "early_stop", eval_every = 5, patience = 4 }

# configs/methods/kvlingo-task.toml   (1013 task recipe; {task} filled from the pair's map entry)
extends = "kvlingo"
[stage1]
nu = 2
[stage1.docs]
set = "task:{task}"
n_train = 465
n_select = 52
stride = 1
token_cap = 6553600
[stage2]
data = { kind = "traces", task = "{task}", n_train = 465, n_heldout = 52, context_len = 32768 }
cont = { length = 1024 }
optim = { steps = 160 }
```

The per-task n values come from each `1013_task_<bench>_*.json`. The pair sets them via `override`, or the preset reads them from the bench's `task_splits` size.

**Eval registry:**

```toml
# configs/evals.toml   (one entry per eval id; per-pair substitution lives in the pair config)
[defaults]
seed = 0
screen_n = 100
context_cap = 32768
map_dtype = "bf16"
[quality_off]
bench = "quality_d50q10"
mode = "choice"
format = "letters"
split = "ctx"
n = 500
scorer = "choice"
group = "long·off"
[quality_think]
bench = "quality_d50q10"
mode = "generate"
thinking = true
budget = [4096, 8192]
n = 500
scorer = "letter"
group = "long·on"
[zebralogic]
bench = "zebralogic"
mode = "generate"
thinking = true
budget = [4096, 8192]
n = 200
scorer = "letter"
group = "short·on"
[deveval]
bench = "deveval"
mode = "generate"
thinking = false
budget = [1024, 4096]
n = 500
scorer = "deveval-v2-clean"
group = "gen·off"
[deveval_think]
bench = "deveval"
mode = "generate"
thinking = true
budget = [4096, 8192]
n = 500
scorer = "deveval-v2-clean"
score_after_think = true
group = "gen·on"
# … hellaswag/piqa/arc (choice, format="option_nll"), contractnli/bamboo/longhealth/longbench2 off+think,
#   qmsum(_think) scorer="qmsum-judge-v1", math500(_think) "math-verify-v1", bcb(_think), zebralogic_cot;
#   each also has label, chance; benches with task_splits=true expose task:<bench>:{train,val}
[suites]
full18 = ["hellaswag","piqa","arc","zebralogic","quality_off","contractnli_off","bamboo_off","longhealth_off",
          "longbench2_off","quality_think","contractnli_think","bamboo_think","longhealth_think","longbench2_think",
          "deveval","qmsum","math500","bcb"]
think_only = ["zebralogic","quality_think","contractnli_think","bamboo_think","longhealth_think","longbench2_think",
              "deveval_think","qmsum_think","math500_think","bcb_think"]
```

**GLM pair:**

```toml
# configs/models/glm5.3.toml
hf_id = "zai-org/GLM-5.3"
revision = "ba32f8c1…"
adapter = "mla_dsa"
tokenizer = "glm4.7-flash"
chat = "glm5"
chat_options = { effort = "high" }
thinking = "always"
seq_prefix = ["[gMASK]", "<sop>"]
weights = "fp8_native"
gpus = 7
prefill_chunk = 2048
geometry = { layers = 78, latent = 512, rope_k = 64, index = 128, index_layers = 21 }

# configs/pairs/glm4.7-flash__glm5.3.toml
source = "glm4.7-flash"
receiver = "glm5.3"
[layout]                                     # relative GPU ids inside the step's allocation
fit  = { gpus = 8, source = [0], receiver = [1,2,3,4,5,6,7] }
eval = { gpus = 8, source = [0], receiver = [1,2,3,4,5,6,7] }
[backends]
answers = "openrouter:glm5.3-zai-fp8"        # Q3
natives = { "glm4.7-flash" = "openrouter:glm47flash-<pinned>", "glm5.3" = "openrouter:glm5.3-zai-fp8" }
parity_n = 20
[maps.sup1k]
preset = "kvlingo"
override = { "stage1.docs.context_len" = 31488, "stage1.intercept" = { index = "auto" } }
[maps.sup1k_nu16]
preset = "kvlingo"
override = { "stage1.nu" = 16, "stage1.docs.context_len" = 31488, "stage1.intercept" = { index = "auto" } }
[evals]
suite = "think_only"
n = 200
arms = ["native:source", "map:sup1k", "native:receiver"]
[plot]
names = { source = "GLM-4.7-Flash", receiver = "GLM-5.3" }
[speed]
teacher_memo_gb = 420
```

`sup1k_nu16` shares `sup1k`'s stats_key, so its stage 1 is a re-solve that takes minutes. A heterofold map entry here fails at `kvt run --plan`.

**Qwen 1.7B → 8B:**

```toml
# configs/pairs/qwen3-1.7b__qwen3-8b.toml
source = "qwen3-1.7b"
receiver = "qwen3-8b"
[layout]
fit  = { gpus = 1, source = [0], receiver = [0] }
eval = { gpus = 1, source = [0], receiver = [0] }
[backends]
answers = "hf"
natives = { "qwen3-1.7b" = "hf", "qwen3-8b" = "hf", "qwen3-4b" = "hf" }
[maps.sup1k]
preset = "kvlingo"
[maps.task_zebralogic]
preset = "kvlingo-task"
task = "zebralogic"
[controls.ft_distill_deveval]
kind = "sft"
task = "deveval"
mode = "full"
target = "traces"
kd = true                                    # Q12
[controls.ft_gold_deveval]
kind = "sft"
task = "deveval"
mode = "full"
target = "gold"
[controls.lora_zebralogic]
kind = "lora_kl"
task = "zebralogic"
rank = 3
[evals]
suite = "full18"
arms = ["native:source", "map:sup1k", "map:task_*", "control:*", "native:qwen3-4b", "native:receiver", "qonly:receiver"]
[plot]
names = { source = "Qwen3-1.7B", receiver = "Qwen3-8B" }
```

The Mistral pair adds `[evals] substitute = { zebralogic = "zebralogic_cot" }`. Its layout is `fit = {gpus=3, source=[0], receiver=[0,1,2], first_share=0.6}`.

**Pipeline:**

```toml
# configs/pipelines/pod-1020.toml
name = "pod-1020"
gpus = 8
retries = 3
push_every_s = 600
[[jobs]]
pair = "glm4.7-flash__glm5.3"
maps = ["sup1k"]
[[jobs]]
pair = "qwen3-1.7b__qwen3-8b"
maps = ["sup1k"]
[[plots]]
kind = "ladder"
source = "qwen3-1.7b"
receivers = ["qwen3-4b","qwen3-8b","qwen3-14b","qwen3-32b"]
map = "sup1k"
```

Phases are always `answers → fit → natives → screen → score → plot → full → score → plot`; there is no per-pipeline override.

**(a) Adding a pair of existing model types:**
1. If a checkpoint is new, write `configs/models/<name>.toml`, then run `kvt smoke --model <name>`.
2. Copy a pair TOML and edit source, receiver, layout, backends, `context_len` override (if the tokenizer needs it), suite and names.
3. Add a `[[jobs]]` entry to a pipeline, then run `kvt run --plan`.

That checks capabilities, a shared tokenizer, backends vs choice evals, and eval ids. No Python changes.

**(b) Adding a new model type:**
1. Write `kvt/models/<family>.py`: the `ModelAdapter` abstract methods plus `capabilities` and `engine`.
2. Add it to `ADAPTERS`, and extend `routing()` for (family, family).
3. Add its chat format to `models/chat.py`.
4. Add a tiny random config to `tests/fixtures/tiny_models.py`. The parameterised contract test then covers it: slot round trip, identity map gives native logits, frozen-prefix grads, padded = unbatched, decode = HF greedy.
5. Add model and pair TOMLs and run `kvt smoke`.

A GQA variant that differs only in RoPE or norms is read from the HF config and needs no new file. Method, trainer, eval and plot code never change.

---

## 4. Storage, paths, keys, migration

`kvt/paths.py` derives everything from `KVT_DURABLE=/workspace/kvt` and `KVT_HOT=/root/kvt`, which are set only by `scripts/env.sh`. Code writes only to hot, and durable mirrors hot by relpath.

| relpath | content | key |
|---|---|---|
| `data/<pin>/` | generic-mix-v1, generic-selfstudy-v1, task splits, qmsum keyfacts, bcb_env refs + MANIFEST | sha |
| `policy/<receiver>/<answers_key>/` | answer sets | §2.7 |
| `stats/<pair>/<stats_key>.safetensors` | final nu-free fp64 moments, permanent | identities, doc token sha, stride, groups, target_cov, capture scheme |
| `maps/<pair>/<run_key>/{map.safetensors, record.json}` | maps; record = resolved config, k decision, NRMSE, curve, provenance (GPU, tf, torch, git) | run_key |
| `results/<eval>/<native/<model> \| mapped/<pair> \| control/<model>>/<rkey>.jsonl` (+`.shard<i>`) | eval rows | result_key |
| `results/…/<rkey>.scores/<scorer@ver>.jsonl` | scores | (id, text sha) |
| `resume/<job_key>/{A,B}/` | checkpoints (two slots, sidecar last) | job_key |
| `runs/<pipeline>/{logs, events.jsonl, plots, status.json, WRITER}` | runner output | name |
| `leases/<step_key>.json` | shared-step leases (answers, natives) | step_key |
| `migration/` | digest map and verify reports | — |
| hot only: `_hot/{weights, venv, captures, teacher, tokcache, scorer_envs, ledger.sqlite, push.sqlite}` | | |

**`result_key`.** Included:
- eval id, bench version, protocol (mode, format, split, thinking, budget, sampling, seed, context_cap, `score_after_think`);
- the arm:
  - `native{model identity, prompt=full|qonly, BackendId.identity()}`
  - `mapped{map digest, source and receiver identity, map_dtype}`
  - `control{model identity, ckpt digest}`

Excluded: n, screen/full, batch, GPU count, **GPU model**, tf/torch. Those are recorded per row and in the header. The plot footer lists GPU types and backends per arm and prints a warning when an arm mixes them. That is how rule 8 stays explicit (Q7).

**Push** (`kvt push`) runs as one writer thread inside the runner, or standalone under a local flock.
- A `timeout 10 stat` probe runs first.
- The sqlite ledger stores `(relpath, size, mtime_ns, sha)`. Only new or changed files are copied, with `shutil.copyfile`, straight to the final name, and the `.sha256` sidecar is written last.
- Growing JSONL files are re-copied whole when their size changes.
- At most one I/O stream. Never deletes. `_hot/` is never pushed.
- Resume state uses alternating A/B slots, so a torn push never destroys the last good state.

**Restore** (`kvt restore --pipeline P`) is a serial reader. It copies only what the DAG needs and skips files whose sidecar sha matches. It never deletes and never copies `/workspace` → `/workspace`.

**Leases.**
- `runs/<p>/WRITER` (pod id + heartbeat) stops a second pod from running the same pipeline unless `--takeover`.
- Shared steps (answers, natives) take `leases/<step_key>.json` (heartbeat 60 s, stale after 10 min). Only the push thread writes these, which keeps the single writer.
- OpenRouter row claims are not needed, because one step holds the lease and runs N threads.

**Migration** (`kvt migrate plan|apply|verify`, on the pod) reads `/workspace/lambda_OT/**` read-only and writes hot, then pushes. Scope: only artifacts behind the current plots of record (Q18): 1013_p1 8B/4B/14B/32B, the ladder, Mistral, GLM, ERNIE.

| artifact | which | conversion | verification |
|---|---|---|---|
| Maps | sup1k 4B/14B/32B (`rc-8660e1807241`), 8B `G2n8sup1k` (Q4), Mistral ν16+BOS `rc-fdbb2bdf6ef3` (+ν8 `rc-f6d4a0544319`, Q10), GLM `rc-0d2800dd76de`, ERNIE, the 1013 task maps (KVLingo and hidden ridge/HeteroFold/rwridge bars) | old format → SlotMap (heads concatenated; x_mean `G=1`, or `G=heads` when they differ; GLM slot rename); record.json carries `migrated_from` | old apply (`~/kvt_ref`) vs `SlotMap.apply` in fp64 on random inputs plus one real capture slice: rel ≤ 1e-10; uncentered W byte-identical; bf16 apply identical bits; `migration/map_digests.json` |
| Answers | `policy_answers/<M>/cap1024`, GLM contract JSON | → answer sets | stored ids decode to text; old stage-2 builder vs new `data/examples` on all 1380 rows: identical (prefix, cont) ids |
| Stats | GLM 16 GB moments (Qwen and Mistral have none) | tensor rename + re-key | re-solve ν8 = migrated base map within 1e-5 rel |
| Results | exactly the file the old plot discovery picked per (eval, arm), plus retry files | re-key, rewrite headers, `map_dtype=bf16`, `api` → BackendId; losing duplicates listed | row multiset and counts equal |
| Scores | plotted scorer versions only | re-key by (id, text sha) | counts equal |
| **Gate** | every kept bar of every plot of record | — | old collector (`~/kvt_ref`) over legacy roots vs new `analysis.results` + ClusterBoot: **bitwise** (n, mean, lo, hi, item-set sha); PNGs reviewed by eye |

---

## 5. Resumability: one mechanism

There are two primitives and one rule.

1. **`RowLog`** covers every per-row stream: answers, natives (local and OpenRouter), mapped evals, scores and task traces.
   - A header, then append-only rows, flushed every 32 rows or 30 s and on SIGTERM/atexit.
   - The reader drops a torn last line with a warning, fails loudly on mid-file corruption, and dedups by id (first row wins). It never rewrites a file it could not read.
   - Work is always `todo = wanted − present`, so screen → full is the same step with a larger n.
   - Shards write `.shard<i>` files and are unioned. Retry passes append rows with `pass="retry"`.
   - Failed rows are never marked done.
2. **`Checkpoint(job_key)`**: `save(name, tensors, state)` writes atomically to hot; `load(name)` returns None or `(tensors, state)`. A field mismatch starts clean and keeps the old state.

| stage | unit | checkpoint |
|---|---|---|
| stage-1 moments | every `moments_checkpoint_docs` (20) docs: per-group accumulators + `docs_done`, train and held-out | Final moments go to `stats/` forever. Mid-pass state is pushed latest-only (A/B) every 60 min (Q8) |
| select_k / NRMSE | (k, doc) / doc | small JSON |
| rwridge | captures (hot) + weighted per-head accumulators | as moments |
| stage 2 (kl_distill, attn_calib) | every held-out check (`eval_every`) / per layer group | params, AdamW, best snapshot, tracker, step (step 0 = base); data order deterministic from step. Held-out teacher logits persisted at `_hot/teacher/<receiver>/<doc sha>/<cont>`. Stop file: `--finalize` keeps the best and finishes; `--pause` exits and keeps state. Pushed latest-only (A/B) every 30 min |
| controls | same as stage 2 via `train/loop.py` | |
| scoring | per row | append |
| plot | stateless | |

**The rule:** each step's `done()` is a pure predicate on durable outputs: a map record exists, a RowLog has n rows, or scores cover all rows. The ledger is advisory. Resume keys never contain the GPU model or tf version; a mismatch is only logged.

---

## 6. Eval, score and plot unification

- **One runner, two modes.**
  - `choice`: letters argmax or option NLL. Local only. Batch 1 per doc with the prefix shared across the doc's questions; options batched.
  - `generate`: an engine first pass plus an out-of-budget retry at `min(retry, context_cap − prompt)`.

  Both write `ResultRow{id, doc, arm, pred, gold, correct|score, pass, finish, gen_tokens, think_tokens, prompt_tokens, text?, option_nll?, served}`.
- **Arms.**
  - `native:M` and `qonly:M` use M's chat format and the backend declared in the pair config.
  - `map:<name>`: the source prefills in the receiver's chat format, the map is applied at `map_dtype`, and the receiver decodes.
  - `control:<name>`: the source with its LoRA/FT weights.

  The chat format always follows the decoding model. `--native-chat` and every GLM branch in eval code are deleted.
- **Benches kept:**
  - hellaswag, piqa, arc, zebralogic (+cot);
  - quality_d50q10, contractnli_d50q10, bamboo_paperqa_16k, longhealth_test, longbench2_28k (off + think);
  - deveval, qmsum, math500, bcb (+think);
  - task splits for the 1013 task benches;
  - deveval_cv folds only if Q12 keeps CV.

  Deleted: babilong, longproc, gsminf, chat_arena, vartrack, logiqa2, zebra_synth, qa_onpolicy, needle and the rest. The phase-2 eval agent derives the final list from the cfgs of the 6 plots of record, and critic #2 checks it.
- **Scoring** runs as CPU steps.
  - Each scorer appends per row to `<rkey>.scores/<scorer@ver>.jsonl`, keyed by (id, text sha).
  - Scorer versions are constants in code; no env overrides.
  - `score_after_think` replaces the `_think` shims.
  - Scorer venvs (deveval harness, bcb, math_verify) are built by a `scorer_env` step, once per pod.
- **Reader.** `analysis.results.values(pair, arm, eval_id, n) -> {item: value}, clusters` opens exactly the path derived from (EvalSpec, arm, declared backend). No globbing, no "most rows wins". It merges retry rows and joins scores; unscored rows count as pending.
- **Plot.** `kvt plot --pipeline P [--phase screen|full]`, one tool:
  - `kind=pair`: groups from evals.toml, bars from `pair.evals.arms`, names from `pair.plot`, chance lines and the `qonly` dashed line.
  - `kind=ladder`: several receivers.
  - CIs: paired doc-clustered ClusterBoot, bit-compatible with `reason_ci` (seed 0, same cluster order, same `n_boot`).
  - Screen phase: the largest common prefix of items across arms (at least `screen_n`), labelled "n=100 (screen)". Incomplete arms show "pending k/N".
  - Deleted: the v2/v2b/rev flags, the subprocess env-root trick, frozen-number captions, and the big→small bars (Q19).

---

## 7. Pipeline runner

- **DAG** (`pipeline/dag.py`), per job (pair × maps):
  ```
  scorer_env (CPU, once per pod)
  answers(receiver, prompt set)            [maps with stored selfstudy continuations]
  traces(receiver, task) = eval(native:receiver, <bench>_train/val, full)   [task maps, controls]
  stats(pair, docs)  ─┐
  answers/traces ─────┴→ fit(pair, map) → eval(map, e, screen) → score → plot(screen) → eval(map, e, full) → score → plot(full)
  natives(model, e, screen → full) → score         (no dependency; scheduled first)
  control(pair, ctrl) → eval(control, e, …) → score
  ```
  Step keys are output keys, so natives shared by two pairs form one node, and stats are shared across ν variants.
- **Resources.** Each step declares `gpus` from the pair layout (Qwen fit 1, Mistral fit 3, GLM fit and eval 8, Qwen natives 1, scoring 0), CPU threads, host RAM, and tokens (`openrouter:<endpoint>` concurrency, `io_heavy`=2).
- **Scheduler.** One process, `kvt run`, ticking every 5 s.
  - Ready steps are ordered by critical path: answers/stats/fit, then natives, then screens, then full.
  - It allocates the lowest free contiguous GPU set atomically and never co-locates two steps on one GPU. A big step that has waited longer than T blocks new small steps.
  - Each step is a subprocess `python -m kvt step <step_key>` with `CUDA_VISIBLE_DEVICES` set, so a CUDA crash never kills the runner.
- **Ledger and leases.** `_hot/ledger.sqlite` stores status, attempt, pid, pgid and heartbeat (30 s).
  - A dead pid or a heartbeat older than 5 min requeues the step.
  - On a fresh pod, the runner rebuilds the DAG, restores, skips durable-done steps and resumes from `resume/`.
- **Retries.** Three attempts with backoff of 1, 5 and 15 min.
  - On OOM, only `"auto"` speed knobs are halved; recipe fields never change.
  - A final failure blocks descendants and stays visible.
  - Scoring runs only after rc == 0 and `done()`.
- **Logs and control.**
  - Logs: `runs/<p>/logs/<step>/<attempt>.log`, plus `events.jsonl`.
  - `kvt status [--json]`: DAG, running steps, GPU use, ETA.
  - `kvt stop <glob> --finalize|--pause`.
  - Push runs after each step and every `push_every_s`.
- **Scripts.**
  - `pod_setup.sh`: get the code at `lily` (Q2), then in parallel `uv sync` with a local uv cache, weight download from the pins (`kvt weights --pipeline P`, GLM first) and `kvt restore`; then scorer envs; then `kvt run`.
  - `env.sh`: the two roots; `HF_HUB_CACHE` (`/dev/shm` for small models, `/root/hf-hub` for GLM); `HF_DATASETS_OFFLINE=1`; thread caps.
  - `watch.sh` (local, reads `~/.config/kvt/pod_addr`): `ssh kvt status --json`; alerts on an unreachable pod, idle GPUs, stale heartbeats, disk/shm/RAM, or a failing `/workspace` probe.

---

## 8. Speedups (exact up to float/GPU noise, auto-sized; recipe knobs unchanged)

| stage | change | expected (estimates) |
|---|---|---|
| stage 2 | Padded batching for train and held-out, generalised from GLM `doc_kl_many`, with the source prefill batched too. Today `loss_many` falls back to batch 1 on unequal sup1k lengths (`distill.py:1109`) | 2–4× s/step on Qwen/ERNIE; less on Mistral and GLM |
| stage 2 | held-out source-prefill cache, GPU teacher memo, recompute off when memory allows | 1.3–2× |
| stage 2 | held-out teachers persisted on hot disk | a restart or refit skips 100 teacher passes (GLM: hours) |
| stage 1 | streaming capture with both models resident (no 100–184 GB `/dev/shm` capstore); durable nu-free moments | ν/centering/fitter variants re-solve in minutes instead of a 15 min–3.5 h recapture |
| stage 1 | GLM: 2 equal-length docs per forward, if the smoke confirms memory | ~1.3–1.5× capture |
| answers / natives | per-row resume; length-bucketed slots (no `65536 // longest`); CUDA graphs by default for dense single-GPU models | 2–3× on long-prompt groups |
| evals | ring sized from this pass's todo items; async next prefill; static MLA+index decode state instead of a per-step DynamicCache rebuild; item sharding across free GPUs for 1-GPU receivers | GLM decode several ×; Qwen 1.3–2× |
| choice | batched options | ~2× on short QA |
| pipeline | natives and screens first; CPU scoring concurrent; ledger push instead of a whole-mirror rsync every 600 s | wall clock; tens of GB/h less `/workspace` writing |

Each change has a CPU test showing batched equals unbatched; padding is masked and sampler streams are per item.

---

## 9. Phased execution plan (one checkout on `lily`, no worktrees)

**Ground rules:**
- Agents never run git. The lead commits each agent's paths after its CPU tests pass (`git commit -- <paths>`).
- Phase-1 files are read-only in phase 2. An interface change goes to `scratchpads/cleanup/ifc_<agent>.md`, and the lead batches and applies these between waves.
- The old code is read-only reference at `~/kvt_ref`, produced by `git archive backup/pre-cleanup-20261019 kvt tools tests sweeps research/kv-transfer/pyproject.toml | tar -x`. That is a plain directory, not a worktree.
- No module in the new tree imports `kvt_ref`.

**Phase 0 (lead, serial, this VM)**
1. Check free disk on this VM (`df -h ~`).
2. Resolve Q1 (untracked files) before anything else. Default if you don't decide: move them non-destructively to `~/kvt_untracked_20261019/` (about 2.7 GB; HOME has room).
3. Commit the 3 dirty files (`instructions/1013_sweep.md`, `reports/1010_big_picture.md`, `tools/map_diag.py`). Tag `backup/pre-cleanup-20261019`. Push nothing (Q2).
4. Export `~/kvt_ref`. Copy the live sweep JSONs to `scratchpads/cleanup/legacy_rc/`. The Mistral rcs are fetched in phase 4.
5. `git rm` all non-kvt material, all old `kvt/*.py` and `kvt/benchmarks`, `tools/`, `tests/`, `sweeps/`, `pytest.ini`, `conftest.py` and tracked `research/`. The untracked `research/kv-transfer/.venv` (tf 4.57.3) stays on disk until phase 3; it is the golden venv.
6. Add the root `pyproject.toml` + `uv.lock` (tf 5.20.1). Check: `uv sync` and `python -c "import torch, transformers"`. Commit.

HEAD is intentionally not runnable until phase 3. Nothing runs on pods in that window.

**Phase 1 (1 architect agent + lead, serial): frozen interfaces**
- **Fully implemented:**
  - `pyproject`, `kvt/{__init__,__main__,cli (skeleton),paths}.py`, `config/*`
  - `store/{atomic,rowlog,checkpoint}.py`
  - `models/{base,registry,rope,chat,placement}.py` (chat covers every family, including glm5/glm4_flash)
  - `engine/base.py` (sampler, bit-compatible)
  - `maps/artifact.py`
  - `methods/base.py`
  - the `base.py` type files: `stats/base.py`, `train/base.py`, `data/base.py`, `gen/base.py`, `evals/base.py`, `pipeline/base.py`
  - `configs/models/*.toml` (8 models), `configs/openrouter.toml`, `configs/methods/*.toml` (kvlingo, kvlingo-task, heterofold(-task), ridge(-task), rwridge(-task)), the 4 pair TOMLs, the `evals.toml` skeleton, `configs/pipelines/{smoke,pod-*}.toml`
  - `tests/fixtures/tiny_models.py` (tiny Qwen3, Ministral3 with yarn β, ERNIE interleaved, Glm4MoeLite, GlmMoeDsa)
  - `tests/fakes/fake_adapter.py`
  - `tests/contract/test_adapter_contract.py`
- **`NotImplementedError` signature stubs** for every phase-2 file.
- **Also delivered:** the dropped-fields list (§2.6) diffed against every kept recipe.
- **CPU tests:** config round trip and hash stability (presets reproduce the field values of `rc-8660e1807241` and `1013_task_*`); RowLog torn line, dedup and shards; checkpoint atomicity and A/B; SlotMap apply/save/load/digest and bf16 path; RoPE round trip; chat ids vs `apply_chat_template` (tokenizer files only, a few MB).
- **Critic #1** (read-only): interfaces vs user decisions, the dropped-fields list, leftover compatibility code, missing capabilities.

**Phase 2 (parallel; disjoint ownership; each agent also owns `tests/<area>/`)**

| agent | owns | deliverable | CPU test (fast; tiny models; FakeAdapter where possible) |
|---|---|---|---|
| A gqa | `models/{gqa,fp8_dequant}.py`, `tests/golden/capture_ministral3.py` + data | Qwen3/Ministral3/Mistral3/ERNIE on tf5 | contract suite; **golden:** tf5 native ministral3 logits vs old custom class (captured with `research/kv-transfer/.venv` + `~/kvt_ref`) ≤1e-4 fp32; dequant vs old on a synthetic block |
| B mla | `models/{mla_dsa,mla_absorb,fp8_grad}.py` | GLM adapter, chunked prefill, absorbed decode, static decode state, ATTENTION_SCORES | contract suite; chunked = unchunked; absorbed = eager; fp8_grad wrapper = autograd on small fp8 linears |
| C stage1 | `stats/{capture,moments}.py`, `methods/{ridge,select_k,nrmse,reldepth_ridge,topk_ridge,recolor,rwridge}.py` | moments over routed groups; four fitters; canonical select_k; NRMSE; intercept auto | synthetic: moment solves = full-tensor fits (1e-8); mid-pass resume = uninterrupted; select_k ordering rule; recolor moment identities; rwridge weighted solve vs old function in `~/kvt_ref` |
| D stage2 | `maps/trainable.py`, `train/*`, `methods/kl_distill.py` | loop, losses, adapters, padded batching, teacher memo | batched = unbatched loss (1e-5); resume = uninterrupted (1e-6); each LossConfig term finite and zero at identity |
| E heterofold + controls | `methods/attn_calib.py`, `controls/finetune.py` | output-side calibration on loop; lora_kl + sft (full/lora, gold/traces, kd) | old tensor helpers ported (fold, loss); MLA refusal; LoRA merge = adapter forward |
| F generation | `engine/{ring,padded}.py`, `gen/{local,openrouter,answers,parity}.py` | engines, generators, answer sets | greedy = HF generate (tiny); per-item streams independent of slots; mocked OpenRouter: no fallback, drift refusal, per-row resume, extend |
| G data | `data/{corpora,prompts,examples,tokcache}.py` | stage-1 doc sets, prompt sets, Example builders | token ids equal `~/kvt_ref` selection/builders on fixture slices |
| H evals | `evals/{benches/*,protocol,arms,choice,generate,run}.py`, `configs/evals.toml` (entries) | runner, kept benches, task splits | item ids and prompts equal old loaders; choice NLL equals reference on a tiny model; retry merge; shard union |
| I scoring + analysis | `scoring/*`, `analysis/*` | scorers, reader, ClusterBoot, plot | ClusterBoot bitwise vs `reason_ci` on fixture rows; scorers equal stored old scores on fixtures; plot renders a fixture tree |
| J pipeline + sync | `pipeline/{dag,scheduler,ledger,runner}.py`, `store/{sync,lease}.py`, `scripts/*` | runner, leases, push/restore | fake steps (sleep/crash/OOM): retry, lease expiry, multi-GPU packing, idempotence; push on tmp dirs never deletes, sidecar last |
| K migration | `kvt/migrate/*` | converters + verifiers + bitwise gate driver | synthetic legacy fixtures written by the old writers in `~/kvt_ref` (header shapes, per-head maps, Glm5Map, policy group stores) |

**Critic #2** runs when A–D have landed: duplication, model-name branches outside `models/`, new env vars, drift from the frozen interfaces, the bench list.

**Phase 3 (1–2 agents, serial): integration**
- Owns `fit.py`, `smoke.py`, `pipeline/steps.py` and `cli.py` wiring.
- Gate: `kvt run tests/e2e/tiny.toml` on CPU, with tiny GQA and tiny MLA pairs, through answers (mock OpenRouter + local) → fit (2 docs, 3 steps) → natives → screen → score (fake scorer) → plot → full. The runner is killed once mid-fit and the final table must be identical.
- grep gates: no `KVT_` reads outside `paths.py`/`env.sh`; no model-name checks outside `models/`; no `kvt_ref` imports; no orphan modules.
- The full CPU suite must finish in under 5 min, with ruff clean.
- Then delete `research/kv-transfer/.venv`.
- **Critic #3** reviews before any GPU time is spent.

**Phase 4 (pod, 8×H200): migration + GPU smokes under one `/workspace` I/O stream**
1. `pod_setup.sh`, with the GLM download (about 817 GB) started at minute 0. Fetch the Mistral rcs into `configs/methods/` (the lead commits them).
2. `kvt migrate apply --only maps,answers,stats`, then verify (CPU, while weights download).
3. Smokes run as `kvt run configs/pipelines/smoke.toml`: Qwen, ERNIE and Mistral concurrently on GPUs 0–4, then GLM on all 8.

| # | smoke | pass |
|---|---|---|
| S1 fidelity (all 8 models) | 4k doc: native vs slot round trip | next-token KL < 1e-3; 32-token greedy agreement ≥ 30 |
| S2 map parity (Qwen 1.7B→8B, Mistral 3 GPUs, ERNIE) | migrated map, first 20 items of quality_off + 10 of zebralogic, vs migrated rows | choice ≥19/20 same prediction, median \|ΔNLL\| < 0.02; generate first 64 tokens identical on ≥7/10 |
| S3 GLM | held-out KL on 4 docs with the migrated map, new vs `~/kvt_ref` in the same tf5.20.1 venv; 4 items static-MLA greedy vs old `glm5.generate`; re-solve from migrated moments | KL rel diff < 1%; 64-token greedy match; NRMSE close to the recorded .173 / .718 / .153 |
| S4 fit + resume (Qwen 1.7B→4B, Mistral, GLM) | 4 stage-1 docs × 2k, 8 stage-2 docs, 4 steps; `kill -9` mid stage 1 and mid stage 2 | resumed = uninterrupted (moments 1e-10 rel; KL curve 1e-3); map loads and evals |
| S5 methods (Qwen 0.6B→1.7B) | topk_ridge (+select_k), recolor+attn_calib, rwridge, lora_kl, sft 2-doc smokes; rwridge on GLM 1 doc (new code) | finish; finite; MLA heterofold refused at plan |
| S6 pipeline | 1.7B→4B, 2 evals, screen_n 10 → plot, one injected crash, push to `/workspace/kvt-smoke` | completes; plot renders; nothing deleted |
| S7 (costs money) | GLM OpenRouter parity, 20 rows | reported only |

4. `kvt migrate apply --only results,scores`, then the **bitwise plot-table gate**. A mismatch blocks phase 5.
5. **Critic #4** reviews the smokes and the migration report.

**Phase 5 (1 agent): docs.** Rewrite CLAUDE.md (roots, runner, no worktree, rules 3 and 8 restated for the new keys), METHODS.md (stage1 × stage2, capabilities, GLM section fixed to match the code), BENCHMARKS.md (evals.toml) and README; prune scratchpads/. **Critic #5** checks docs against code.

**Phase 6:** after your sign-off, delete `kvt/migrate/` and the golden capture scripts. The golden data files stay.

---

## 10. Risks and open questions

**Risks**
- **tf5 native `ministral3` vs the old custom class** (Llama-4 query scaling, yarn attention_scaling 1.416). The CPU golden (agent A) and S2 catch it; the fix is a small override in `gqa.py`.
- **tf 4.57 → 5.20.1 for Qwen and ERNIE.** New rows next to migrated rows differ at float level. S2 measures it, and `map_dtype=bf16` keeps the map arithmetic identical.
- **New code with no reference:** the MLA `attention_mass`, the static MLA decode state and the batched stage 2. Each has a contract test plus a smoke.
- **Moments on durable storage:** about 31 GB (→8B), about 45 GB (→32B), about 50 GB (Mistral) of fp64 pushed through geesefs. The push is serial; mid-pass pushes happen at most hourly.
- **The old collector may not import under tf5 on the pod.** Fallback: run it with a throwaway tf 4.57 venv built from `~/kvt_ref/research/kv-transfer/pyproject.toml`.
- **HEAD is unrunnable between phases 0 and 3.** The tag and `~/kvt_ref` cover this, and no pod work happens in that window.

**Open questions for you** (none of these are settled by your decisions)
1. **Untracked files are not protected by the tag:** `weights/G2n8sup1k.safetensors` (2.4 GB, the 8B map), `kvt/glm.py`, `.rs1017/`, `.rs1018/`, `.ft1015_tmp/`, `investigations/` (295 MB), `papers/`, `texts/`, `plots/`, `scratchpads/glm_pod` and about 70 reports/scratchpads. Move them to `~/kvt_untracked_20261019/` (default), commit some (which?), or delete?
2. **Pushing.** Pods get code by `git pull` of `lily` (current repo flow), so `lily` must be pushed before phase 4. OK to push `lily` then, and also push the backup tag (needed for `~/kvt_ref` on the pod; the alternative is scp of a tarball)? Main is never touched.
3. **GLM OpenRouter data mixes providers.** Policy answers mix z-ai/fp8 and sail-research/fp8; natives used Z.AI for ZebraLogic and Sail elsewhere. Migrate as a declared legacy multi-provider set (read-only, plots annotated), split by provider, or regenerate on one endpoint (costs money; the GLM map would need a refit)? Which endpoint becomes the pin going forward?
4. **The 8B `G2n8sup1k` map** was trained on cap-4096 answers truncated to 1024. Migrate it as the 1.7B→8B `sup1k`, with provenance recorded, or refit on cap-1024 for a uniform ladder?
5. **Recolor alone on MLA.** It needs only moments, so this design allows recolor + kl_distill on GLM; only the HeteroFold preset (via attn_calib) fails fast. Your decision text gates "HeteroFold/Recolor". Should recolor also be capability-gated?
6. **rwridge on MLA semantics** (new code): one weight per (layer, token) summed over heads. Should the mass use dense softmax or the DSA-selected keys on GLM-5.3's indexer layers? Should the index slot be unweighted?
7. **GPU model out of every key**, with a plot footer and a warning instead. Is that acceptable under rule 8, or should the runner refuse to mix H200/B200 within one result key or one moments accumulation?
8. **Push cadence for large resume state:** mid-pass moments every 60 min, stage-2 state every 30 min, latest-only A/B slots that overwrite their own previous slot. Or push only at stage boundaries?
9. **Concurrent pods** writing `/workspace/kvt`: allowed with WRITER + shared-step leases, or enforce one active pod?
10. **BOS as a model property.** Mistral = `<s>`, so the ν8-no-BOS map and rows become legacy (migrated read-only, not reproducible from HEAD). ERNIE stays `seq_prefix=()` to keep its map valid. Confirm both.
11. **GLM QuALITY-think budget:** natives used 4096 → 8192 retry; the mapped arm used 4096 only. Use 4096/8192 for every arm, which needs a mapped retry pass?
12. **Controls:** keep `lora_kl` (rank 3, task-matched) and `sft` (full/lora; targets gold and receiver traces; `kd`). Also keep `8b_filt` rejection-sampled targets and the DevEval repo-grouped 4-fold CV (plus its `deveval_cv*` benches), or drop them and refit at the recorded (lr, epoch)?
13. **Dropped unlisted knobs:** `draw_len`, `chat_layout=transcript`, `continuation=repeat`, `heldout_source`, `min_response`, `trace_target=8b_filt`, `trace_loss=ce`, `key_renorm`, J0/J1 prefill-LoRA. Plus whichever default-only fields the phase-1 list adds. OK?
14. **Corpora:** keep generic-mix-v1, generic-selfstudy-v1 and task:<bench>. Dropping fineweb, evalmatched and the other domain pools makes the hidden 1013 generic ridge/HeteroFold bars (fineweb) rows-only, not reproducible from HEAD. OK? Corpus-mode stage 2 (prefix_mix, pair_shuffle) would then run on generic-mix-v1 only.
15. **`timing`/`latency`/`receiver_maptime`** (speedup claims, rule 6): port as a `kvt bench` step, or drop?
16. **Dataset builders** (`generic_data`, selfstudy builders): keep so corpora can be rebuilt, or rely on the sha-pinned files in `data/`?
17. **`instructions/` and `docs/`** are not in your keep list, and 27 docstrings cite them. Delete both?
18. **Migration scope:** only artifacts behind the current plots of record, or also older 1013/1015 study rows?
19. **Big→small bars** in the migrated 1013 plot: drop them (fusion is gone) or keep their rows as frozen legacy arms?