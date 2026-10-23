#!/usr/bin/env bash
# RULER synthetic set in a pair's OWN tokenizer (NVIDIA/RULER prepare.py, the 13 standard tasks), the raw input of a
# kvt RULER pin. CPU only. The windows below must equal the bench's globals [benches.ruler_gen] windows.
#
#   scripts/ruler_generate.sh <work_dir> <tokenizer_dir> [jobs] [num_samples]
#   python -m kvt.evals.benches.longctx build-ruler ruler_gen <work_dir> <tokenizer_dir> <tokenizer_id> <revision>
#
# The Mistral pin (eval-ruler-mistral, 2026-10-23, on the pod, CPU): source scripts/env.sh;
#   RULER_PYLIB=/root/ruler_mistral_pylib nice -n 19 ionice -c3 scripts/ruler_generate.sh /dev/shm/mistral_prep/ruler \
#     /dev/shm/hf-hub/models--mistralai--Mistral-Medium-3.5-128B/snapshots/22b2b868a15677cfa6061277ed2f653d1349a9ab 12 10
#   then build-ruler ruler_gen ... mistralai/Mistral-Medium-3.5-128B 22b2b868a15677cfa6061277ed2f653d1349a9ab
#
# <work_dir>/RULER        = NVIDIA/RULER at RULER_COMMIT (cloned when missing)
# $RULER_PYLIB (default <work_dir>/pylib) = RULER's extra deps at pinned versions (uv pip --target; the kvt venv
#                           supplies the rest); on an exec-capable filesystem (scipy's .so; /dev/shm may be noexec)
# <work_dir>/sources      = the haystack / QA inputs (Paul Graham essays, SQuAD v2.0 dev, HotpotQA dev distractor),
#                           fetched once by RULER's own download scripts, then copied into the pin (sources/) so the
#                           set is reproducible without the live websites
# <work_dir>/out/<2^k>/<task>/validation.jsonl, k = 12..18, max_seq_length = 2^k - 192 (the prompt + a 128-token
#                           answer budget fit the 2^k window), num_samples (default 10) per task, random_seed 42
#                           (RULER's default), template "base" (no model template: kvt applies the chat format).
# Threads: <jobs> parallel prepare.py runs (default 12), one tokenizer thread each; run it under nice / ionice.
set -euo pipefail

WORK=$(realpath "$1"); TOK=$(realpath "$2"); JOBS=${3:-12}; NUM=${4:-10}
PYLIB=${RULER_PYLIB:-$WORK/pylib}
RULER_COMMIT=c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a
TASKS="niah_single_1 niah_single_2 niah_single_3 niah_multikey_1 niah_multikey_2 niah_multikey_3 niah_multivalue
niah_multiquery vt cwe fwe qa_1 qa_2"
PY="${UV_PROJECT_ENVIRONMENT:?source scripts/env.sh first}/bin/python"

mkdir -p "$WORK"
if [ ! -d "$WORK/RULER" ]; then
  git clone -q https://github.com/NVIDIA/RULER.git "$WORK/RULER"
fi
if [ "$(git -C "$WORK/RULER" rev-parse HEAD)" != "$RULER_COMMIT" ]; then
  git -C "$WORK/RULER" checkout -q "$RULER_COMMIT"
fi
# One local fix (scripts/ruler_qa_floor.patch): qa.py shrinks an item's haystack by 10 documents after a too-long draw
# and, upstream, can step below the question's own documents (HotpotQA: 10), where every draw raises and the loop
# never ends (Mistral tokenizer, window 4096, HotpotQA item 7). The fix stops the shrink at the question's own
# documents; wherever upstream terminates, its output is unchanged.
PATCH="$(dirname "$(realpath "$0")")/ruler_qa_floor.patch"
if ! git -C "$WORK/RULER" apply --reverse --check "$PATCH" 2>/dev/null; then
  git -C "$WORK/RULER" apply "$PATCH"
fi
uv pip install -q --python "$PY" --target "$PYLIB" --no-deps wonderwords==2.2.0 tenacity==9.1.2 \
  html2text==2025.4.15 beautifulsoup4==4.13.4 soupsieve==2.7 scipy==1.16.2

J="$WORK/RULER/scripts/data/synthetic/json"
mkdir -p "$WORK/sources"
# cwe's word list is a git-lfs object in RULER (the clone holds the pointer): its media URL, checked against the oid
EW_SHA=affcd6d45fdf3cc843d585c99c97ad615094e760e6c4756b654bab6c73bc2eca
if [ ! -f "$WORK/sources/english_words.json" ]; then
  wget -q "https://media.githubusercontent.com/media/NVIDIA/RULER/$RULER_COMMIT/scripts/data/synthetic/json/english_words.json" \
    -O "$WORK/sources/english_words.json"
fi
echo "$EW_SHA  $WORK/sources/english_words.json" | sha256sum -c --quiet
cp "$WORK/sources/english_words.json" "$J/english_words.json"
for f in PaulGrahamEssays.json squad.json hotpotqa.json; do
  if [ -f "$WORK/sources/$f" ] && [ ! -f "$J/$f" ]; then cp "$WORK/sources/$f" "$J/$f"; fi
done
if [ ! -f "$J/squad.json" ]; then
  wget -q https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json -O "$J/squad.json"
fi
if [ ! -f "$J/hotpotqa.json" ]; then   # RULER's pinned HF mirror (its download_qa_dataset.sh fallback)
  wget -q https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json -O "$J/hotpotqa.json"
fi
if [ ! -f "$J/PaulGrahamEssays.json" ]; then
  (cd "$J" && PYTHONPATH="$PYLIB" "$PY" download_paulgraham_essay.py)
fi
for f in PaulGrahamEssays.json squad.json hotpotqa.json; do
  [ -f "$WORK/sources/$f" ] || cp "$J/$f" "$WORK/sources/$f"
done

# prepare.py runs its task script as `python ...`: the kvt venv's python (first on PATH; no wrapper in <work_dir>, which
# may be the noexec /dev/shm), RULER's deps on the path, offline tokenizer
mkdir -p "$WORK/nltk_data" "$WORK/logs"
export PATH="$(dirname "$PY"):$PATH" PYTHONPATH="$PYLIB" NLTK_DATA="$WORK/nltk_data" HF_HUB_OFFLINE=1
[ "$(command -v python)" = "$PY" ] || { echo "python on PATH is not $PY" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="" TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
"$PY" -c "import nltk; nltk.download('punkt', '$WORK/nltk_data', quiet=True); nltk.download('punkt_tab', '$WORK/nltk_data', quiet=True)"

job() {  # <window> <task>
  local L=$1 T=$2
  cd "$WORK/RULER/scripts/data"
  python prepare.py --save_dir "$WORK/out/$L" --benchmark synthetic --task "$T" --tokenizer_path "$TOK" \
    --tokenizer_type hf --max_seq_length $((L - 192)) --model_template_type base --num_samples "$NUM" \
    --random_seed 42 > "$WORK/logs/$L-$T.log" 2>&1
  local n; n=$(cat "$WORK/out/$L/$T/validation.jsonl" 2>/dev/null | wc -l)
  echo "$L $T $n"
}
export -f job; export WORK TOK NUM
for k in 18 17 16 15 14 13 12; do for t in $TASKS; do echo "$((1 << k)) $t"; done; done \
  | xargs -P "$JOBS" -L 1 bash -c 'job "$0" "$1"'
