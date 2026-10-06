# Source-capture collector device-total contract amendment

Status: prospective, additive recovery only. This document does not authorize a GPU rerun, a tensor read, or a tensor hash.

## Frozen evidence

- The reviewed source-capture GPU phase completed once with 64 new captures and strict-zero cleanup. The phase is not rerun by this amendment.
- The original collector and test remain immutable at `7dd42778ae1a5a0e8eddd577bc7b0fb68305b36917a436bf8fd2b25f6aff161e` and `b1f83ce5c546b3878d671dbca9617d29ebb201ccef0389a2a2023770de9f8475`.
- The path-contract collector and test remain immutable at `fcb8cacbe047d3f73ba550f597998b48d8525e25f45ab265788a69dd3b8fa600` and `ee19adfe739a16e1503b716fc452e497d6651ad0e93556c1a02747551691a268`.
- The failed path-contract collection is preserved in `capture-collector-error-v1.json`, SHA-256 `527e65dc5ff925e17dcec2349b38cf30343e88a0adbf3d63676692fd75726f89`. It failed during metadata validation with `admission changed`, before the first new-tensor hash.
- The immutable upload manifest and protocol are `aa2cf08ae2dafe6e4e637f912ba80b469cabde7752455302cd39f9da65cde0a6` and `03df38cd71866128ed94a2d58c154145ea0419eef5f185931c63cb5eb9ca2fcd`.

## Root cause and corrected contract

The failed collector incorrectly required NVML `admission.gpu.total_bytes` to equal Torch `runtime-controls.device_total_memory`. The completed run recorded `102625181696` bytes from NVML and `101468602368` bytes from Torch. These are two valid capacity domains exposed by different APIs.

The additive collector keeps every scientific and resource bound unchanged: minimum free GPU 50 GiB, allocator 44 GiB, own-process ceiling 43 GiB, host availability 64 GiB, RSS ceiling 64 GiB, and disk reserve 30 GiB. It requires:

1. Torch device capacity is a positive integer at least the 44 GiB allocator bound.
2. NVML admission capacity is a positive integer at least the 44 GiB allocator bound, with `0 <= free_bytes <= total_bytes` and `free_bytes >= 50 GiB`.
3. Every NVML resource row has exactly the admission NVML total and still satisfies all allocation, ownership, host, disk, chronology, and cleanup checks.
4. No equality is asserted between the Torch and NVML total-capacity values.

## Two-stage recovery

The first authorized action is a metadata-only prehash dry run. It executes the complete remote semantic, lifecycle, resource, lock, owner, installed-file, exact-64 physical-file-inventory, and metadata-inventory checks, then exits immediately before the tensor-hash function. Its receipt must report zero historical hashes, zero new-tensor hashes, and zero tensor values loaded. It persists a separate one-shot claim, raw response, and validated receipt.

Only after independent review of that receipt may the additive collector perform the sole physical verification of the 64 currently unaccepted new tensors. The full pass requires the reviewed prehash receipt, retains all existing same-FD hashing and closure checks, and does not read, hash, copy, or transport historical tensors. A failed prehash or full pass has no automatic remote retry.

This amendment changes no cases, order, model, capture tensors, scientific controls, resource caps, qualification flags, or acceptance gates.
