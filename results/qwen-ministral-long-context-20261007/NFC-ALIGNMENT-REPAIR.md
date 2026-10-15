# NFC alignment repair and evidence

The frozen natural-development attempt stopped after 27 cases because Qwen's
pinned tokenizer normalizes U+2126 OHM SIGN to U+03A9 OMEGA. Decoding exactly
reproduces NFC(input), but src-v004 required the raw string byte for byte.
The frozen input files, token IDs, models and scientific gates remain unchanged.

The first candidate, immutable src-v005, accepted declared NFC with matching
backend IDs and original-coordinate offsets. Independent review rejected it:
those offsets alone do not certify consumed text when normalization composes
or reorders characters. It was never used for a GPU benchmark. Its positive
CPU receipt is retained as insufficient evidence, alongside the review failure.

Immutable src-v006 keeps exact-decode and pointwise substitutions on their
existing paths. Complex NFC additionally records certified consumption ends.
Original text is divided conservatively before ASCII starters; each unit is
normalized once, and concatenation must equal whole-string NFC. Re-encoding
normalized text must preserve IDs. A token can establish a shared source end
only at a unit boundary with no overlap from the next token. Target anchors
represent fully consumed units. Original tokenizer spans remain separately
available; ineligible source states cannot establish shared boundaries.

The regression Ae + combining acute + X exercises a token ending inside the
UTF-8 encoding of é while the following token also includes X. Certified original
ends are (1, None, 4), giving alignment (0, 0, 0, 2). A ceiling-only projection
would incorrectly expose an incomplete character state at the middle boundary.

Independent review passed 75 focused tests plus 796 complex-string property
checks covering 1,943 certified prefixes. The real frozen data contains eight
NFC-changing cases: seven pointwise substitutions and one training document
with i + combining dot below becoming ị. No case was removed. Supplemental
CPU verification must cover all 304 cases, all 608 original/donor prefixes,
explicit fallback accounting, and 36 synthetic cases against preserved v004.
No repaired-version GPU benchmark is claimed by this document.

Evidence: src-v005-nfc-review-rejection.json,
src-v006-independent-tokenization-review.json,
natural-nfc-normalization-classification.json,
natural-nfc-complex-units.json, and the natural-alignment-v003 receipts.
