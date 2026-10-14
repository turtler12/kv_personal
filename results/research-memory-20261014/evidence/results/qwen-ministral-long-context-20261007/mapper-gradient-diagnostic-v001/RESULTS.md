# Mapper gradient diagnostic results

The fixed twelve-case diagnostic completed in 512.40 seconds, with no optimizer or parameter updates. Both language models remained frozen; the mapper hash is identical before and after. All mapped receiver calls used only the query suffix and teacher-forced answer, with no receiver context prefill.

All four preregistered retrieval/composition groups meet the small-perturbation criterion. Median relative gradient changes before and after clipping are:

- 16384:lookup: 0.748% before clipping; 0.710% after clipping. Median cosines exceed 0.99997.
- 16384:composition: 0.631% before clipping; 0.625% after clipping. Median cosines exceed 0.99997.
- 32768:lookup: 0.488% before clipping; 0.486% after clipping. Median cosines exceed 0.99997.
- 32768:composition: 0.673% before clipping; 0.630% after clipping. Median cosines exceed 0.99997.

These are development gradient measurements, not accuracy results. They do not establish why the 128-step paired training produced equal accuracy, equivalence of AdamW updates, or a capacity limit. Raw gradient tensors were not retained; independent review recomputed the summaries from saved per-case statistics. There was no repeated-identical-VJP noise control.

The prior mapped accuracy remains 13/24 at 16K and 9/24 at 32K. Original scientific gates are unchanged and final outcomes remain unread.
