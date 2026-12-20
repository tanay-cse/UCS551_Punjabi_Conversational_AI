# Phase 1.6: Quality Checks and Go/No-Go Expansion Criteria

## 1. Automated & Manual Quality Checks
Before any pilot data is accepted or expanded to 300 base queries (900 utterances), every utterance must pass five checks (implemented as an automated audit script + manual review log):

1. **Schema & Completeness Check:**
   - Zero missing/null values in required columns; valid enum values for `intent`, `representation`, `source_type`, `speech_act`.
   - Exact 3:1 ratio per `base_query_id` (`gurmukhi`, `romanized`, `code_mixed`).
2. **Duplicate & Near-Duplicate Detection:**
   - **Exact duplicates:** 0 allowed after whitespace/case/punctuation normalization.
   - **Near-duplicates:** Compute pairwise character 3–5 gram TF-IDF cosine similarity within each `(intent, representation)` slice. Any pair with similarity $> 0.85$ is flagged for manual inspection and rewritten if it reflects template repetition.
3. **Representation Purity Check:**
   - `gurmukhi`: 0 Latin characters (`[A-Za-z]`), Gurmukhi Unicode (`\u0A00-\u0A7F`) $\ge 70\%$ of non-space/non-punctuation characters.
   - `romanized`: 0 Gurmukhi characters; manual audit confirming Punjabi lexicon (no English content words where Punjabi equivalents exist, except degree/system acronyms like `B.Tech`, `CGPA`, `NOC`).
   - `code_mixed`: 0 Gurmukhi characters; must contain $\ge 1$ English content token and $\ge 2$ Punjabi grammatical/lexical tokens.
4. **Cross-Representation Meaning-Preservation Check:**
   - Manual side-by-side review of all 50 triplets (`gurmukhi`, `romanized`, `code_mixed`) verifying identical intent, identical core ask, and no added/dropped constraints (e.g., adding a fee mention in one representation that shifts it toward `Fees`).
5. **Ambiguity & Intra-Annotator Consistency Check:**
   - **Blind Re-Annotation:** Shuffle a 20% stratified sample (30 pilot utterances across all 5 intents and 3 representations) with `intent` hidden, re-label using the Phase 1.2 guidelines after a cooling-off period, and compute Cohen's $\kappa$ and raw agreement.
   - Flag any utterance where two intents appear plausible for boundary-rule refinement.

## 2. Go / No-Go Criteria for Dataset Expansion (50 → 300 Base Queries)
Expansion to the full 300 base queries (900 utterances) is **BLOCKED** unless **all** Go criteria are satisfied:

| Criterion | Go Threshold | No-Go Action |
| :--- | :--- | :--- |
| Schema & Group Integrity | 100% pass (50 `base_query_id`s, 150 rows, 10/intent) | Fix missing/malformed rows |
| Exact Duplicates | 0 exact duplicates | Deduplicate and re-author |
| Near-Duplicate Rate | $< 5\%$ pairs $> 0.85$ cosine similarity (all resolved) | Rewrite repetitive templates |
| Representation Purity | $100\%$ script compliance; $\ge 98\%$ lexicon compliance | Reclassify or rewrite impure rows |
| Meaning Preservation | $\ge 95\%$ triplets verified equivalent ($100\%$ after fixes) | Align mismatched triplets |
| Blind Re-Annotation Agreement | Cohen's $\kappa \ge 0.85$ (raw agreement $\ge 88\%$) | Refine disambiguation rules in `02_intent_taxonomy` |
| Ambiguity Rate | $< 10\%$ borderline/multi-intent flags | Tighten guidelines before scaling |
