"""Data of a tiny ``configs/`` tree (the repo's globals, models with an extends base, an endpoint, a prompt set, method
presets + a task template and its per-bench table, a control template, evals, recipes, a pair, a pipeline)."""

from __future__ import annotations

from pathlib import Path

FILES: dict[str, str] = {
    "globals.toml": (Path(__file__).resolve().parents[2] / "configs/globals.toml").read_text(),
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
sampling.think = { temperature = 0.6, top_p = 0.95, top_k = 20, min_p = 0.0, presence_penalty = 0.0 }
sampling.nothink = { temperature = 0.7, top_p = 0.8, top_k = 20, min_p = 0.0, presence_penalty = 0.0 }
weight_gb = 1.0
prefill_chunk = "none"
""",
    "models/tiny-a.toml": """
extends = "_gqa"
label = "Tiny A"
hf_id = "Qwen/Qwen3-1.7B"
revision = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
geometry = { layers = 28, kv_heads = 8, head_dim = 128 }
""",
    "models/tiny-b.toml": """
extends = "_gqa"
label = "Tiny B"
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
data = { kind = "selfstudy", prompts = "generic-selfstudy-v1", mapped = "context+instruction", n_train = 1280, n_heldout = 100, prompt_cap = 8192, context_len = 9216, answers_cap = 1024 }
cont = { source = "stored", mode = "natural", length = 1024, supervise = "both", window = "turn_prefix", supervise_question = false, on_unclosed = "drop" }
adapter = { kind = "lowrank", rank = 16, init_std = 0.02, alpha = "none", train_means = false }
loss = { reduce = "example_mean", terms = { kl = { kind = "kl", weight = 1, divergence = "forward", teacher_topk = "none" } } }
optim = { steps = 640, eff_batch = 8, lr = 3e-4, schedule = "constant", warmup_steps = 32, weight_decay = 0, grad_clip = 1 }
heldout = { every = 5, source = "same", path = "train_fp32" }
stop = { kind = "early_stop", patience = 4, min_delta = 0 }
""",
    "methods/kvlingo-nu2.toml": """
extends = "kvlingo"
[stage1]
nu = 2
""",
    "methods/_tasks.toml": """
[deveval]
bench = "deveval"
docs_train = 209
docs_select = 12
items_train = 454
items_heldout = 66
trace_tokens = 1024
[qmsum]
bench = "qmsum"
docs_train = 178
docs_select = 13
items_train = 1280
items_heldout = 100
trace_tokens = 512
""",
    "methods/kvlingo-task.toml": """
extends = "kvlingo"
[stage1]
nu = 2
[stage1.docs]
source = "task"
name = "{bench}"
n_train = "{docs_train}"
n_select = "{docs_select}"
stride = 1
scan_limit = 0
token_cap = 6553600
[stage2.data]
kind = "traces"
task = "{bench}"
traces_eval = "{task}@traces"
n_train = "{items_train}"
n_heldout = "{items_heldout}"
context_len = 32768
trace_tokens = "{trace_tokens}"
[stage2.cont]
length = "{trace_tokens}"
""",
    "methods/ridge.toml": """
seed = 0
stage2 = "none"
[stage1]
kind = "reldepth_ridge"
nu = 4
lam = 0.01
center = true
intercept = { "*" = "none" }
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
map_dtype = "bf16"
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
[quality]
bench = "quality_d50q10"
modes = ["off", "on"]
input = "long"
output = "short"
split = "ctx"
n = 500
label = "QuALITY"
chance = 0.25
[quality.off]
mode = "choice"
format = "letters"
budget_first = "none"
budget_retry = "none"
sampling = "none"
scorer = "none"
[quality.on]
mode = "generate"
format = "chat"
budget_first = 4096
budget_retry = 8192
sampling = "think"
order = "round_robin"
scorer = "letter"
label = "QuALITY (think)"
[quality.on.prompt]
answer_pattern = 'Answer:\\s*\\(?([A-J])\\b'
boxed_fallback = true
[deveval]
bench = "deveval"
modes = ["off"]
input = "long"
output = "long"
format = "chat"
split = "ctx"
budget_first = 1024
budget_retry = "none"
sampling = "nothink"
n = 454
scorer = "none"
task_splits = true
label = "DevEval"
[deveval.off]
mode = "generate"
[deveval.traces]
think = "off"
mode = "traces"
[suites]
core = ["quality@off", "quality@on"]
""",
    "evals/short.toml": """
extends = "_base"
[hellaswag]
bench = "hellaswag"
modes = ["off"]
input = "short"
output = "short"
split = "full"
n = 500
label = "HellaSwag"
[hellaswag.off]
mode = "choice"
format = "option_nll"
budget_first = "none"
budget_retry = "none"
sampling = "none"
scorer = "none"
""",
    "pairs/tiny-a__tiny-b.toml": """
source = "tiny-a"
receiver = "tiny-b"
[backends]
answers = "hf"
natives = { "tiny-a" = "hf", "tiny-b" = "openrouter:tiny-b-pinned" }
[speed]
teacher_memo_gb = 420
[data]
pool = "generic-mix-v1"
prompts = "generic-selfstudy-v1"
""",
    "recipes.toml": """
[maps.sup1k]
preset = "kvlingo"
evals = "selection"
[maps.nu16]
preset = "kvlingo"
evals = "selection"
override = { "stage1.nu" = 16, "stage1.intercept" = { index = "auto" } }
[controls.lora]
preset = "lora"
tasks = ["deveval"]
evals = ["quality@on"]
""",
    "pipelines/pod.toml": """
gpus = 8
retries = 3
retry_backoff_s = [60, 300, 900]
allow_paid = true
screen_n = "none"
[[jobs]]
pair = "tiny-a__tiny-b"
maps = ["sup1k"]
controls = []
evals = ["core"]
think = ["off"]
arms = ["native:source", "map:sup1k", "native:receiver"]
[[plots]]
name = "ladder"
pairs = ["tiny-a__tiny-b"]
""",
    "controls/lora.toml": """
kind = "lora_kl"
task = "{bench}"
rank = "{rank}"
alpha = 3.0
init_std = 0.02
targets = ["q_proj", "v_proj"]
seed = 0
data = { kind = "traces", task = "{bench}", traces_eval = "{task}@traces", n_train = "{items_train}", n_heldout = "{items_heldout}", context_len = 32768, trace_tokens = "{trace_tokens}" }
cont = { source = "stored", mode = "natural", length = "{trace_tokens}", supervise = "both", window = "turn_prefix", supervise_question = false, on_unclosed = "drop" }
optim = { steps = 160, eff_batch = 8, lr = 3e-4, schedule = "constant", warmup_steps = 8, weight_decay = 0, grad_clip = 1 }
heldout = { every = 5, source = "same", path = "eval_dtype" }
stop = { kind = "early_stop", patience = 4, min_delta = 0 }
[tasks]
deveval = { rank = 3 }
""",
}


def write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.lstrip())
    return path
