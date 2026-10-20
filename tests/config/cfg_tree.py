"""Data of a tiny ``configs/`` tree (models with an extends base, an endpoint, a prompt set, method and control presets,
evals, a pair, a pipeline)."""

from __future__ import annotations

from pathlib import Path

FILES: dict[str, str] = {
    "models/_gqa.toml": """
adapter = "gqa"
adapter_options = {}
tokenizer_id = "Qwen/Qwen3-1.7B"
tokenizer_revision = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
chat = "qwen3"
chat_options = {}
thinking = "toggle"
seq_prefix = []
weights = "bf16"
fp8_bwd_dtype = "none"
rope = { k = "half", v = "none" }
context_max = 32768
hf_cache = "shm"
gpus = 1
prefill_chunk = "none"
""",
    "models/tiny-a.toml": """
extends = "_gqa"
hf_id = "Qwen/Qwen3-1.7B"
revision = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
geometry = { layers = 28, kv_heads = 8, head_dim = 128 }
""",
    "models/tiny-b.toml": """
extends = "_gqa"
hf_id = "Qwen/Qwen3-8B"
revision = "b968826d9c46dd6066d109eabc6255188de91218"
geometry = { layers = 36, kv_heads = 8, head_dim = 128 }
""",
    "openrouter.toml": """
["tiny-b-pinned"]
model = "tiny-b"
slug = "qwen/qwen3-8b"
provider = "novita"
quantization = "bf16"
reasoning = {}
effort = "none"
thinking_modes = ["on", "off"]
reasoning_returned = "full"
reask = { empty_accept_from = 3, cut_extra = 64, cut_rounds = 3 }
rpm = 60
workers = 4
""",
    "prompts/generic-selfstudy-v1.toml": """
contexts = { pin = "generic-selfstudy-v1", file = "contexts.jsonl" }
assign = { rule = "sha256_mod", salt = "generic-v1", tag = "template", missing_fill = "first" }
assemble = { template = "{context}\\n\\n{instruction}", empty_instruction = "{context}" }
[families.dialogue]
thinking = false
templates = [{ name = "summarize", text = "Summarize the meeting above." },
             { name = "speaker", text = "What did {speaker} propose?" }]
[families.chat]
thinking = true
templates = [{ name = "as-is", text = "" }]
[provenance]
context_cap = 7500
max_prompt = 8192
count_tokenizer = { cut = "Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218" }
derived_from = {}
rules = { rows = "fixture" }
""",
    "methods/kvlingo.toml": """
seed = 0
[stage1]
kind = "reldepth_ridge"
nu = 8
lam = 0.01
center = false
intercept = { "*" = "none" }
solve_dtype = "float32"
[stage1.docs]
source = "pool"
name = "generic-mix-v1"
families = {}
n_train = 200
n_select = 32
context_len = 32768
stride = 16
select_stride = 1
scan_limit = 160000
token_cap = 0
[stage2]
kind = "kl_distill"
data = { kind = "selfstudy", prompts = "generic-selfstudy-v1", mapped = "context+instruction", n_train = 1280, n_heldout = 100, prompt_cap = 8192, context_len = 9216, answers_cap = 1024, answers_sampling = { think = { temperature = 0.6, top_p = 0.95, top_k = 20 }, nothink = { temperature = 0.7, top_p = 0.8, top_k = 20 } } }
cont = { source = "stored", mode = "natural", length = 1024, supervise = "both", window = "turn_prefix", supervise_question = false, on_unclosed = "drop" }
adapter = { kind = "lowrank", rank = 16, init_std = 0.02, alpha = "none", train_means = false }
loss = { reduce = "example_mean", terms = { kl = { kind = "kl", weight = 1, divergence = "forward", teacher_topk = "none" } } }
optim = { steps = 640, eff_batch = 8, lr = 3e-4, schedule = "constant", warmup_steps = 32, weight_decay = 0, grad_clip = 1, betas = [0.9, 0.999], eps = 1e-8 }
heldout = { every = 5, at_step0 = true, metric = "forward_kl", source = "same", path = "train_fp32" }
stop = { kind = "early_stop", patience = 4, min_delta = 0 }
""",
    "methods/kvlingo-nu2.toml": """
extends = "kvlingo"
[stage1]
nu = 2
""",
    "methods/ridge.toml": """
seed = 0
stage2 = "none"
[stage1]
kind = "topk_ridge"
lam = 0.01
score_lam = 1e-6
score_slots = ["k", "v"]
k_candidates = [1, 2, 4]
center = true
solve_dtype = "float64"
[stage1.docs]
source = "pool"
name = "generic-mix-v1"
families = { web = 200 }
n_train = 200
n_select = 25
context_len = 16384
stride = 16
select_stride = 1
scan_limit = 160000
token_cap = 0
""",
    "evals/_base.toml": """
[defaults]
seed = 0
screen_n = 100
context_cap = 32768
map_dtype = "bf16"
filter_tokenizer = "qwen3-1.7b"
task_splits = false
score_after_think = false
chance = "none"
order = "bench"
data = ["eval-raw"]
[defaults.prompt]
context = ""
question = "Question: {question}"
answer_cue = "\\nAnswer:"
option_line = "\\n{letter}. {option}"
letters = "ABCDEFGHIJ"
continuation = " {option}"
chat_instruction = ""
strip_before_instruction = true
qonly_context = "(document omitted)\\n\\n"
chat_joiner = "\\n\\n"
short_fallback = "Question: "
answer_pattern = "none"
boxed_fallback = false
""",
    "evals/long.toml": """
extends = "_base"
[quality_off]
bench = "quality_d50q10"
mode = "choice"
format = "letters"
split = "ctx"
thinking = false
budget_first = "none"
budget_retry = "none"
sampling = "none"
sampler = "none"
loop = "none"
n = 500
scorer = "none"
group = "long-off"
label = "QuALITY"
chance = 0.25
[quality_think]
bench = "quality_d50q10"
mode = "generate"
format = "chat"
split = "ctx"
thinking = true
budget_first = 4096
budget_retry = 8192
sampling = { temperature = 0.6, top_p = 0.95, top_k = 20 }
sampler = "continuous-v1"
loop = { min_period = 4, max_period = 256, repeats = 3, check_every = 256, stop = true }
order = "round_robin"
n = 500
scorer = "letter"
group = "long-on"
label = "QuALITY (think)"
[quality_think.prompt]
answer_pattern = 'Answer:\\s*\\(?([A-J])\\b'
boxed_fallback = true
[suites]
core = ["quality_off", "quality_think"]
""",
    "evals/short.toml": """
extends = "_base"
[hellaswag]
bench = "hellaswag"
mode = "choice"
format = "option_nll"
split = "full"
thinking = false
budget_first = "none"
budget_retry = "none"
sampling = "none"
sampler = "none"
loop = "none"
n = 500
scorer = "none"
group = "short-off"
label = "HellaSwag"
""",
    "pairs/tiny-a__tiny-b.toml": """
source = "tiny-a"
receiver = "tiny-b"
stage1_context_len = {}
map_override = {}
arms = ["native:source", "map:sup1k", "native:receiver"]
[layout]
fit = { gpus = 1, source = [0], receiver = [0], first_share = 1.0 }
eval = { gpus = 1, source = [0], receiver = [0], first_share = 1.0 }
[backends]
answers = "hf"
natives = { "tiny-a" = "hf", "tiny-b" = "openrouter:tiny-b-pinned" }
parity_n = 20
[maps.sup1k]
preset = "kvlingo"
evals = "selection"
[maps.nu16]
preset = "kvlingo"
evals = "selection"
override = { "stage1.nu" = 16, "stage1.intercept" = { index = "auto" } }
[controls.ft_gold]
preset = "ft-gold-deveval"
evals = ["quality_think"]
[evals]
suite = "core"
add = []
drop = []
substitute = {}
n = {}
n_all = "none"
[plot]
source = "Tiny A"
receiver = "Tiny B"
models = {}
[speed]
teacher_memo_gb = 420
""",
    "pipelines/pod.toml": """
gpus = 8
retries = 3
retry_backoff_s = [60, 300, 900]
push_every_s = 600
push_moments_every_s = 3600
push_resume_every_s = 1800
heartbeat_s = 30
stale_after_s = 300
allow_paid = true
screen_n = "none"
[[jobs]]
pair = "tiny-a__tiny-b"
maps = ["sup1k"]
controls = []
evals = []
[[plots]]
name = "ladder"
kind = "ladder"
pair = "none"
source = "tiny-a"
receivers = ["tiny-b"]
map = "sup1k"
stats = { n_boot = 10000, boot_seed = 0, ci = "percentile95", gap_require_sig = false, gap_require_positive = false }
""",
    "controls/ft-gold-deveval.toml": """
kind = "sft"
task = "deveval"
prompts_eval = "deveval_task"
n_train = 454
mode = "full"
target = "gold"
target_eval = "none"
supervise = "both"
on_unclosed = "drop"
finished_only = false
kd = false
kd_weight = 0
rank = 0
alpha = 0
dropout = 0
targets = []
lr = 1e-5
epochs = 2
checkpoint_epoch = 2
eff_batch = 8
weight_decay = 0
grad_clip = 1
warmup_frac = 0.03
schedule = "cosine"
seed = 0
""",
}


def write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.lstrip())
    return path
