# V11: completed training, failed reproducibility check

Llama3.1-8B → Qwen2.5-72B V11 completed 1,024 GPU training updates, but its
required exact reproduction of V10's mapper state at update 512 failed.
Development and final evaluation did not run. V11 has no answer-quality or
latency result and remains an immutable failed attempt.

The intended experiment changed the training budget from one to two passes over
the same 512 cases. The architecture, rank 64, learning rate 7.5e-6, residual-only
training policy, frozen language models, paired factual interventions, loss,
precision and evaluation gates stayed fixed. All nine checkpoints were saved.
The original-host CPU proof rejected the `down` tensor at update 512 before
allowing evaluation.

## What the evidence establishes

- Starting mapper tensors match V10 exactly. All seven frozen tensor fields
  match at updates 0, 128, 256, 384 and 512.
- Training cases, their order through update 512, capture manifests, paired
  context metadata and ridge-fit numerical records match V10. Capture tensors
  were not independently rehashed by the diagnostic.
- The first forward loss, answer cross-entropy and cache MSE match exactly.
  The first gradient norm differs: V10 0.4162384272 versus V11 0.4165791869,
  approximately 0.0819%. Forward losses begin differing at update 2.
- At update 512, cross-run differences are 0.7555% of the learned `down` update
  norm and 3.6426% of the learned `up` update norm. Their update-direction
  cosines are 0.9999728 and 0.9993364. All compared tensors remain finite.

This pattern supports numerical variation during backward computation followed
by accumulated optimizer differences. It does not independently prove the cause.
The residual differences violate V11's exact-state requirement, regardless of
whether their eventual effect on answer quality would be small.

The follow-up is a bounded GPU diagnostic: replay only the first training update
in four fresh processes, two using each source version, with the same starting
checkpoint and capture pair. Compare gradients and the single optimizer update
within and between versions. Keep the existing numerical settings, preserve
all prior outputs, and do not evaluate V11 or weaken its failed requirement.

## Evidence and scope

The state comparison ran on CPU on the original H100 host, with CUDA hidden and
the shared campaign lock held. It read checkpoints in place and returned only
aggregate statistics and hashes. Training itself ran on four H100 GPUs. Neither
checkpoint tensors nor frozen datasets were transferred to the local machine.

The raw diagnostic is
`remote-evidence/reproducibility-diagnostic-v1/result.json`, SHA-256
`0814c4d4278ecfea5bffa2077a5a278856d0975ff24bdbde7681ad3afbb8f122`.
Its independent validation is
`remote-evidence/independent-reproducibility-diagnostic-v1-validation.json`,
SHA-256 `aba3fb6fc5dd45838528dd284d44d348c05cf743ab9731925183a0de9be1ce93`.
The failed proof and supervisor receipts are retained under `remote-evidence`.

The intended evaluation remains synthetic eight-record recall. No general-language
capability or long-context quality conclusion follows from this diagnostic.
