"""Data of a tiny ``configs/`` tree (models with an extends base, an endpoint, method presets, evals, a pair, a pipeline)."""

from __future__ import annotations

from pathlib import Path

FILES: dict[str, str] = {
    "models/_gqa.toml": """
adapter = "gqa"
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
rpm = 60
workers = 4
""",
    "methods/kvlingo.toml": """
seed = 0
[stage1]
kind = "reldepth_ridge"
nu = 8
lam = 0.01
center = false
intercept = { "*" = "none" }
[stage1.docs]
source = "pool"
name = "generic-mix-v1"
families = {}
n_train = 200
n_select = 32
context_len = 32768
stride = 16
scan_limit = 160000
token_cap = 0
[stage2]
kind = "kl_distill"
data = { kind = "selfstudy", prompts = "generic-selfstudy-v1", n_train = 1280, n_heldout = 100, context_len = 9216, answers_cap = 1024, answers_sampling = { think = { temperature = 0.6, top_p = 0.95, top_k = 20 }, nothink = { temperature = 0.7, top_p = 0.8, top_k = 20 } } }
cont = { source = "stored", heldout_source = "same", mode = "natural", length = 1024 }
adapter = { kind = "lowrank", rank = 16, hidden = 0, activation = "none", init_std = 0.02, alpha = "none", train_means = false }
loss = { kl = 1, divergence = "forward", teacher_topk = "none", attn_out = 0, attn_map = 0, hidden = 0, layer_every = 1 }
optim = { steps = 640, eff_batch = 8, lr = 3e-4, schedule = "constant", warmup_frac = 0.05, weight_decay = 0, grad_clip = 1 }
stop = { rule = "early_stop", eval_every = 5, patience = 4, min_delta = 0 }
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
n = 500
scorer = "letter"
group = "long-on"
label = "QuALITY (think)"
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
n = 500
scorer = "none"
group = "short-off"
label = "HellaSwag"
""",
    "pairs/tiny-a__tiny-b.toml": """
source = "tiny-a"
receiver = "tiny-b"
[layout]
fit = { gpus = 1, source = [0], receiver = [0], first_share = 1.0 }
eval = { gpus = 1, source = [0], receiver = [0], first_share = 1.0 }
[backends]
answers = "hf"
natives = { "tiny-a" = "hf", "tiny-b" = "openrouter:tiny-b-pinned" }
parity_n = 20
[maps.sup1k]
preset = "kvlingo"
[maps.nu16]
preset = "kvlingo"
override = { "stage1.nu" = 16, "stage1.intercept" = { index = "auto" } }
[controls.ft_gold]
kind = "sft"
task = "deveval"
prompts_eval = "deveval_task"
n_train = 454
mode = "full"
target = "gold"
target_eval = "none"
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
[evals]
suite = "core"
add = []
drop = []
substitute = {}
n = {}
n_all = "none"
arms = ["native:source", "map:sup1k", "native:receiver"]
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
""",
}


def write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.lstrip())
    return path
