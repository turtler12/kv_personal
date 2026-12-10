# Fixed native blocks with Mini-translated gaps

Final cache rows use the original token positions. Small's independent block prefills use consecutive local positions; this is not equivalent to native full-prefix computation (see [the position audit](INKLING_FIXED_BLOCK_POSITION_AUDIT.md)). Split the document prefix into right-aligned 1,024-token blocks. Small prefills selected blocks independently, each with the original 12-token opening and up to 128 preceding document tokens. The half policy takes every second block; quarter takes every fourth. The last block is always native. No content selector is used.

Selected Small blocks supply their full global K/V rows at the corresponding original positions. Actual Mini 6-visit features and the trained depth-6 mapper fill the remaining global rows. The final Small block supplies all local caches and convolution histories. Small then consumes the original fixed 1,024-token suffix and produces the answer.

The all-native-block control prefills every independent block. Standard full-context native Small is also measured, separately. Reading every block independently does not establish full-context native quality.

## Runtime change and exactness

Only 16 global key/value maps survive the final merge. The other 272 maps are overwritten by native terminal-block states and are omitted from runtime residency. The verified checkpoint contains **109,051,904 surviving parameters, 218,103,808 BF16 bytes**.

The canonical implementation preserves the CPU BF16 mapper’s 8,192-row GEMM shapes, including rows subsequently overwritten by native blocks. This prevents a sparse-row optimization from silently changing floating-point results. Native blocks initially execute one at a time, matching the independent reference. GPU mapping and batched native blocks are separate, explicitly labeled schedules.

On the actual frozen QuALITY 1,724-token prefix and RULER 7,080-token prefix, the pruned CPU mapper reproduced all 128 global K/V tensors per prompt exactly from verified stored Mini captures. The target tensors were poisoned before recomputation. This proves the pruned mapping mathematics; live serving parity and answer quality remain separate requirements.

## Timed validation

1. Run fresh optimized native Small on the exact natural canaries and matched 32K/64K/128K inputs. Keep the full uncached warmup cost separately.
2. Compare all 2,304 target tensors per natural canary against the independently constructed fixed-block reference. Retain native and transferred client times to first token, fresh nonces, hashes and all-rank load receipts.
3. Measure canonical CPU mapping at 32K/64K with three different prompts. Record actual overlapping Mini and Small work, mapping, and receiver stages without summing overlapping durations.
4. If time permits, gate and time GPU mapping at 64K/128K, export actual receiver states for all 12 development questions, then test batched native blocks. Changed tensors require fresh full-budget quality evaluation; reference scores are not inherited.

The client clock includes arena allocation, original Mini prefill, all selected Small block prefills and overlap tokens, mapping, cache installation, and first Small token. Weight/model startup is excluded. Reference tensor auditing and durable exports are marked separately.

## Paths and stop condition

- Service: `kvt_vllm/inkling_fixed_blocks_timing.py`.
- Client: `scripts/inkling_fixed_blocks_timing.py`.
- Lease controller: `scripts/inkling_fixed_blocks_window.py`.
- Host root: `/home/ubuntu/inkling-fixed-block-speed-20261210` on Inkling.
- Ticket: `54888bf1965ffcb383519ed8cc570fad4e2443fd82e7441769f42265f7651448`.
- Ready: `c7bb08f33e877cdec190dcd13fbafcb3b5f0948a170895f69f7e1cfd5532cf8c`. This pre-lease amendment binds the canary-first resumable reference producer; speed runtime and controller hashes are unchanged.
- Raw results: `results/<case>/summary.json`; exported states and unchanged generation plans accompany gate cases.
- CPU recorded-state proof: `cpu-recorded-global-gate.json`.
- Cloud archive: `r2:onetriangle-research/inkling-2/mini-to-small/inkling-fixed-block-speed-20261210`.

The sole coordinator grants this 10–15-minute slot after assigned official work. A separate guard stops only this ticket's containers and records the actual GPU process list before release. Nothing may run beyond 17:44 UTC. Staging and CPU proof are complete; live results are pending that grant.

## Conditional DeepSeek fallback

A separately staged fallback can use DeepSeek if development quality justifies a timing slot and Inkling cannot fit one. It does not supersede or grant itself either existing host lease. The inference archive and numerical code are unchanged; only host paths, storage root, container label and lease identity differ. It starts with fresh native controls on DeepSeek.

- Root: `/home/ubuntu/inkling-fixed-block-speed-deep-20261210`.
- Ticket: `b8bfb8ce0384d44f7d0d8fdafb4db76fcf47a2c8f4100643704d1adaf1993eb7`.
- Ready: `4528845d1aa3b7b63dc79249f0836bc86bbc61de3ee4e52688eeb39da481a29f`.
- Grant: `LEASE_GRANTED`, host `deepseek`, purpose `fixed-block-speed-deep`, matching ready SHA and 600–900 seconds before the same 17:44 cutoff.
- Reference proof: `reference-materialized.json`: all 48 target rank files from the two canaries and three modes match the producer's hashes, byte sizes and original prefix hashes. The 100-file R2 reference bundle passed read-back with zero differences at 15:22:39 UTC.
- Independent CPU audit after release: `/home/ubuntu/inkling-fixed-block-post-audit-deep-20261210`; it checks BF16 int16 bits and rank identities, not just numerical equality.

The ready file retains its original staging-time `reference_bytes_pending` flag because its hash is immutable. The separate, verified `reference-materialized.json` records completion. Neither staging proof is a measured latency or generated-answer result.
