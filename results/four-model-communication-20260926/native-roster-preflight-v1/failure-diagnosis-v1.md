# Native roster comparison failure diagnosis

This diagnosis is read-only. The 64-case cohort and all gates remain retired as executed; no row is relabeled, removed, rescored, or proposed for training.

## Finding

The comparison failure is a genuine native task failure on this prompt family, not a discovered label, rendering, answer-boundary, or EOS bug. The comparison task is substantially harder for these recipients than the three retrieval-style categories, so the result does not establish general native-recipient invalidity outside the frozen gate.

## Direct evidence

- Recomputing the answer from `cases-v1.json` as the color attached to the unique maximum score among the eight records with `candidate == true` reproduced all 32 stored comparison labels: 16 cases times original/counterfactual. Every eligible score set contained exactly eight distinct integers, with no maximum tie. Every counterfactual rotated the eligible scores and changed the winning color.
- The semantic prompt is explicit. `prepare_data.py:191-218` labels each row as `ranked/background` or `included/excluded`, instructs the model to compare only the eligible rows, asks for the color at the largest value, and requests one lowercase value. The frozen renderer at `mesh_rendering.py:316-348` places the instruction in the system message, the complete unsorted table in a user message, an assistant `Ready.` acknowledgement, and the question in a final user message. No conflicting instruction or alternate answer appears in that construction.
- Background rows are not sufficient to explain the failures. The 8-row cases contain no background rows, yet Qwen3 scored 4/6 optimization and 0/6 internal-validation original/counterfactual directions at that length. Across comparison lengths, Qwen3 scored optimization `{8:4/6, 16:1/6, 32:1/4}` and internal validation `{8:0/6, 16:0/6, 32:1/4}`.
- Qwen3 scored 7/32 comparison directions while scoring 96/96 lookup, prose, and relation directions in the same execution path. Its 25 wrong comparison rows all terminated on the primary EOS, and all 25 teacher-forced final EOS positions matched. In every one, the answer-token portion was wrong under both teacher forcing and greedy generation. Teacher-forced exactness and greedy exactness never disagreed on the 32 comparison rows. This rules out the suffix seam or stop-token handling as the cause of Qwen3's comparison deficit.
- Granite was strongest on comparison at 20/32, but its 12 wrong comparison rows show the same pattern: all terminated on primary EOS, all teacher-forced EOS positions matched, and the answer color was wrong. Wrong answers did not consistently select the global maximum, first eligible row, or last eligible row: among Granite's 12 errors, 8 matched none of those simple alternatives, 2 matched the first row, 1 the last eligible row, and 1 the global maximum.
- Qwen3's 25 errors likewise do not support one data-indexing bug: 12 matched none of those alternatives, 9 matched the first eligible row, 3 the last eligible row, and 1 the global maximum. Outputs remained mostly valid colors, indicating failure to perform or retain the scoped maximum rather than failure to follow the output vocabulary.
- Phi3 sometimes appended the winning score after a correct color, causing an EOS/format failure, but that is a model instruction-following behavior rather than a mislabeled seam. It does not explain Qwen3 or Granite, whose comparison failures above ended cleanly with the wrong color.

## Interpretation

The evidence supports a recipient reasoning and prompt-task limitation: the models often fail to select the maximum from an unsorted symbolic table and then bind that row back to its color. Longer tables and the internal wording generally worsen results, but even eight eligible rows fail, so filtering background rows is not the sole difficulty. The exact split between numeric maximum selection and key-to-color binding is not identifiable from the current single-output prompt.

## Smallest clean next probe

Use a fresh, calibration-only native cohort with unsorted scores, balanced winning positions, fresh opaque keys/colors, and no reuse of these 64 cases. For each table, predeclare two diagnostic questions before outcomes:

1. return the opaque key belonging to the maximum eligible score;
2. given that key explicitly, return its color.

Vary only the eligible table size over small fixed levels such as 2, 4, and 8; retain unsorted order and never expose the winner through sorting or position. The first question isolates maximum selection, while the second isolates key-to-color lookup. Run the full frozen cohort without pruning and treat it only as native-task calibration. This probe would determine which operation fails without lowering the existing gates or converting any retired case into training data.
