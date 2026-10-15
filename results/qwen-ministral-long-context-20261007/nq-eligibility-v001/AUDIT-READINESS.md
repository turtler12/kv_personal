# Whole-document NQ audit readiness

Prepared and locally verified; not deployed or run against the corpus. Changes are confined to the new audit operator, its tests and this readiness evidence.

Validation: **31 focused tests passed**, Ruff passed, compilation passed, CLI help passed. Tests use synthetic records/tiny local Parquets plus extraction-only validation of the previously saved single public metadata sample. They do not estimate corpus eligibility.

The locked policy uses the exact provisional quote-plus-occurrence JSON prompt, 256 generated-token reserve, target framed totals in the inclusive 90–100% bands for 16K/32K, full visible documents, no cropping/windows/padding, and source total at most the actual pinned 40960. At least two certified nonempty short-span annotations are required; yes/no labels are reported separately.

Future pilot command (root review and upload first):

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /home/ubuntu/qwen-ministral-long-context-20261007/runtime/bin/python /home/ubuntu/qwen-ministral-long-context-20261007/nq-eligibility-v001/audit_full_documents.py --stage pilot --work-dir /home/ubuntu/qwen-ministral-long-context-20261007/nq-eligibility-v001/audit-whole-visible-v001 --manifest /home/ubuntu/qwen-ministral-long-context-20261007/nq-eligibility-v001/hf-pinned-dev-object-manifest.json --source /home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218 --target /home/ubuntu/.cache/huggingface/hub/models--mistralai--Ministral-3-14B-Instruct-2512-BF16/snapshots/62fe147ff09274aafff903249ac86f3e6c827a85 --campaign-source /home/ubuntu/qwen-ministral-long-context-20261007/src-v006
```

After inspecting the pilot, the same command with `--stage full` explicitly resumes the same policy and cursor, capped at two hours cumulative active time. The pilot stops after 200 records or ten minutes; all seven objects must pass exact full-file LFS SHA256 checks before any eligibility scan. Limits are 2 GiB cumulative download, 8 GiB working-directory disk, 8 GiB RSS/address space, and two CPU cores/threads. No model weights or inference are used.

Primary outputs in the work directory: `audit-policy.json`, verified `dataset-object-manifest.json`, `audit.sqlite` (records, compressed source/serialization provenance and transactional cursor), and `dev-full-document-eligibility.json`. No final split is created.

Remaining caveats:

- No corpus download or eligibility scan has run; all seven full-file LFS hash validations remain pending. The HF conversion is pinned but is not claimed byte-identical to inaccessible official GCS objects.
- The input is a serialization variant: all non-HTML official token surfaces joined with one ASCII space. Official HTML, tokens, byte spans and token-to-character sidecars remain available in compressed transactional SQLite provenance. Publisher token surfaces can differ from raw HTML bytes; neither is silently substituted for the other.
- The quote-plus-occurrence prediction adapter is not implemented or validated by this operator. It must use exact boundary-aligned occurrences and only document, sidecar and prediction, never gold. Every arm must use the same document-assisted postprocessing. Generated-text exact match is not official span-based scoring.
- Planned scoring is fixed-decision official short-answer recall on the >=2 extractive annotation cohort, equivalent to per-case exact accuracy for that cohort. Do not optimize a confidence threshold. Re-audit lengths if the exact final prompt changes.
- Canonical URL/title and identical visible-content clusters are provisional. Near-duplicate and redirect review remains necessary before final split or disjointness claims. No final split, adequacy claim or model-ready claim is emitted.
- 8 GiB RLIMIT_AS is stronger than the RSS bound and may conservatively refuse tokenizer/runtime virtual mappings. This yields an incomplete resource result; it must not be silently relaxed after seeing eligibility counts.
- Local full pinned-tokenizer integration is unavailable because local Transformers lacks MistralCommonBackend/mistral_common. Parent verified all required packages in existing Lily runtime via lily-cpu-resource-inventory-20261014T035506860047Z.json. No dependency installation is needed.
- Pilot wall time includes imports, all seven verified downloads, hashing and scanning, so it may stop before 200 records. Full continuation is a separate explicit invocation, shares the cumulative two-hour cap and requires a recorded pilot. Crashed/interrupted partial files and committed records are preserved.
- Policy, code hash, tokenizer asset hashes, adapter hashes and prompt bytes are locked before downloads/scan. Changed code or prompt requires a new work directory. SQLite stores atomic record/cursor commits instead of separate JSONL sidecars to avoid duplicate or skipped resumed rows.

File hashes and machine-readable commands are in `audit-full-documents-readiness.json`.

Predeployment finalization correction: the previous source and evidence are preserved in `prereview-24e15f927bfb`. Aggregation now streams report payloads in two database passes, with checks between rows and output chunks. Five seconds of the existing stage cap are reserved for finalization; the last second and 16 KiB disk reserve protect the compact `terminal-status.json` receipt. The hard alarm remains armed through saves. Failed or capped detailed summaries preserve the original execution error and explicitly mark `summary_complete=false`; accounting continues through terminal writes. No full-summary stdout rendering occurs outside the cap.

Actual pinned-tokenizer CPU integration on Lily passed with the exact 8 GiB address-space bound, CUDA disabled and two CPU cores/threads: 960 MB RSS, 5.606 GB virtual size, 3.608 seconds. See `lily-runtime-limits-preflight.json`; the earlier local integration limitation remains local only.

Terminal receipt failures after a successful detailed summary now downgrade process status and mark summary incomplete; two injected-failure tests prevent false success.

Final predeployment correction: terminal-save or accounting failures downgrade complete/pilot_complete to failed or resource_limit_incomplete, mark summary incomplete, and retain the original error. Injected post-summary I/O-failure and resource-cap tests pass.
