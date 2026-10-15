# Qwen3-8B to Ministral-3-14B: long-context translation

User-authorized October 6, 2026: use the existing four GPUs and iterate until
successful translation beyond 8K. This is a new campaign; existing experiments
and results remain untouched. No model weights are trained.

## Fixed scope

- Source: Qwen/Qwen3-8B, existing revision
  b968826d9c46dd6066d109eabc6255188de91218.
- Receiver: mistralai/Ministral-3-14B-Instruct-2512-BF16, revision
  62fe147ff09274aafff903249ac86f3e6c827a85, text decoder only.
- Primary context budgets: 16,384 and 32,768 target tokens including query and
  decode reservation. Record actual source/target lengths and fact locations.
  A later 65,536-token test requires explicit Qwen YaRN configuration and a
  separate model-configuration hash; it cannot reuse 32K claims silently.
- Source prefills context; translated pre-RoPE K/V is inserted into receiver
  cache. Receiver sees only query/prompt suffix and generated tokens.
- Capture source keys before Qwen key normalization; this augmented transfer
  representation is explicitly distinguished from a standard post-norm cache.
- Separate head-mixing K/V maps, three source-layer inputs centered at normalized
  depth with offsets -4, 0, +4; compare affine distillation and rank64 SiLU
  residual. Preserve every attempt and its data/model/runtime hashes.

## Progression and acceptance

1. CPU tests and tiny random-weight native cache reinjection/gradient tests.
2. Native real-model and exact split-native checks at 2K, 16K and 32K before
   training. Establish that native receiver solves the test contract.
3. Ridge initialization using paired public/synthetic calibration prefixes,
   chunked feature accumulation and an independently held-out development set.
4. Receiver-output distillation and answer supervision, with explicit affine
   and nonlinear candidates. Use development only for decisions and selection.
5. Freeze selected checkpoint and inference settings before a fresh final.

Primary scientific success at EACH 16K and 32K length: at least 64 fresh,
independent factual cases (lookup, separated two-record composition and prose
retrieval), mapped exact accuracy at least 95% and within five percentage points
of native. Native must be at least 95%; otherwise diagnose the task/model
contract rather than claim a transfer pass. Wrong-source must follow changed
facts at least 90%; source-zero and no-context must establish context dependence.
Exact split-native must match native within documented numerical precision.
Generated answer IDs, termination, forward lengths and real cache positions are
retained. No answer can be obtained by target full-context prefill or fallback.
For the offline final audit, synthetic mapped accuracy must exceed each of
source-zero and no-context by at least50percentage points. Native reconstruction
must retain identical greedy IDs, first-logit cosine at least0.999 and maximum
absolute first-logit error at most0.5 (BF16). These numerical checks were fixed
before the first real-model smoke; current GPU admission remains queued.

Synthetic success is a milestone, not completion of broad-context validation.
Also evaluate a public natural-document QA benchmark with long evidence-bearing
contexts on disjoint calibration/development/final documents. Require mapped
quality at least 90% of native on a minimum 64-item frozen long-context final,
report confidence intervals, and require a material native vs no-context gap.
Use the public benchmark's scoring contract and do not fabricate long-document
evidence by padding short questions. If sufficient native headroom is absent,
record that failure and select another development benchmark before final use.
Before any model outcomes, define material natural-document headroom as native
accuracy at least15percentage points above no-context accuracy, with paired
confidence intervals reported. Public cases with truncation retain explicit
support-risk metadata. Frozen final cases are never filtered by native outcomes.
The natural-document wrong-source control substitutes a different frozen
document from the same split and budget while retaining the original question
and answer. Donor choice is deterministic and based only on identity and token
fit. Report its score and paired difference from mapped quality; distinguish
this unrelated-document control from synthetic counterfactual fact following.

Systems success: warm handoff (alignment, translation, device transfer, receiver
query and first token) faster than receiver re-prefill at both long lengths,
same receiver placement and dtype. Also report fresh-source-inclusive timing,
full-answer time, GPU occupancy and peak memory; do not describe warm savings as
cold savings. Use paired measurements and preserve all failures/outliers.

## Resources and continuation

Host ubuntu@209.20.157.40; GPUs 0–3 only. Existing context-extension-v1 is using
these devices. Preparation/downloads may run on CPU now, GPU work must acquire
/home/ubuntu/cross-family-scale72-20261003/h100-campaign.lock and wait for that
experiment to finish. Preserve GPU4–7 and all other hosts/services.

Use isolated /home/ubuntu/qwen-ministral-long-context-20261007, immutable source
versions, hash manifests, append-only attempt directories and atomic progress
records. The App heartbeat `iterate-qwen-to-ministral-long-context-kv-transfer`
continues this task every 15 minutes; inspect before launching and never duplicate
jobs. User absence is not a reason to stop at launch or at synthetic smoke.

## Resource update and source feasibility — October 13, 2026

The user requested the Qwen 64K check now and explicitly permitted any GPU.
That permission supersedes the earlier 0–3 restriction for this requested run;
all existing processes and reservations still remain untouched. Source64 selects
an unoccupied GPU on the known host only after acquiring the existing shared
campaign lock and that GPU's existing reservation lock. It never preempts a job.

The separately recorded source-only comparison uses native Qwen at32K and
explicit YaRN at64K with factor2, original32768 and original theta1000000.
See SOURCE64-RUN.md for its twelve-case-per-budget development design. This
preliminary feasibility result does not satisfy or replace any fixed campaign
acceptance gate above. The original primary gates and final data are unchanged.
At23:44UTC the user explicitly approved the exact source64 eight-file payload
and manifest for the named destination. It was uploaded and its27CPUtests passed
on the remote runtime. Queue3730785 now waits for the shared/per-device locks;
see CONTINUATION.md for the current attempt and receipts. The separate original
v004 payload was not part of that approval or upload.


## Explicit alternate-host source64 approval — October 13, 2026

The user approved the exact immutable source64-v001 bundle and run on
ubuntu@68.209.73.165 (lily) after being told the first host was occupied.
This source diagnostic now uses an idle H100 there, under its host-local
source64-resource.lock and existing /tmp/onetriangle-gpu-N.lock. The original
host's queue was cancelled only after verifying its identity and no children;
its shared lock and unrelated jobs remain untouched. This host-specific resource
update supersedes older source64 host restrictions; scientific gates are unchanged.

## Main transfer resource approval — October 14, 2026

The user explicitly approved the prepared main-transfer bundle and continued
campaign operations on Lily (ubuntu@68.209.73.165). Use its two idle H100s only
after holding the existing campaign-supervisor.lock, source64-resource.lock and
both existing per-GPU reservation locks. The exact src-v004 bundle is deployed;
all scientific gates above remain unchanged. No unrelated jobs may be preempted.
