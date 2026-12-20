# Phase 1.3: Linguistic Representation Criteria

Each `base_query_id` is authored in **three meaning-equivalent linguistic representations**. Strict operational boundaries are enforced to prevent representation collapse (e.g., making `romanized` and `code_mixed` indistinguishable).

## 1. Representation Definitions

### A. `gurmukhi` (Pure Gurmukhi Punjabi)
- **Script:** Strictly Gurmukhi Unicode block (`U+0A00–U+0A7F`), standard punctuation, and Arabic/Gurmukhi numerals. **Zero Latin characters** (`A–Z, a–z`) allowed.
- **Lexicon & Syntax:** Natural Punjabi grammar and vocabulary. Common academic terms may use standard Gurmukhi equivalents or widely accepted Punjabi transliterations in Gurmukhi script (e.g., ਦਾਖਲਾ, ਫੀਸ, ਪ੍ਰੀਖਿਆ, ਹੋਸਟਲ, ਪਲੇਸਮੈਂਟ).
- **Example (`Admission`):** *"ਬੀ.ਟੈਕ ਵਿੱਚ ਦਾਖਲੇ ਲਈ ਆਖਰੀ ਤਾਰੀਖ ਕੀ ਹੈ?"*

### B. `romanized` (Romanized Punjabi — Latin Script, Punjabi Lexicon)
- **Script:** Strictly Latin script (`A–Z, a–z`), digits, and standard punctuation. **Zero Gurmukhi Unicode characters** allowed.
- **Lexicon & Syntax:** Punjabi grammar and **Punjabi vocabulary** written phonetically in Latin script (e.g., *daakhla, pariksha/imtihaan, kamra/niwas, naukri/rozgar, rupaye/kharcha, tareekh, dastavez*).
- **Orthographic Realism:** Natural phonetic spelling variations are permitted across queries (e.g., *kive / kiven*, *tusi / tussi*, *kithe / kitthe*, *aa / hai*) to reflect real user typing, but **English content words must NOT be used** where a natural Punjabi word exists.
- **Boundary vs. `code_mixed`:** If an utterance uses English domain nouns/phrases like *"admission form"*, *"last date"*, *"hostel allotment"*, *"placement drive"*, it belongs in `code_mixed`, **not** `romanized`.
- **Example (`Admission`):** *"B.Tech vich daakhle layi aakhri tareekh ki hai?"* (Note: degree acronym `B.Tech` is an unavoidable proper program code; all surrounding lexicon is Punjabi).

### C. `code_mixed` (Punjabi–English Code-Mixed)
- **Script:** Latin script (`A–Z, a–z`), digits, and standard punctuation (matching how university students type in WhatsApp/web chat).
- **Lexicon & Syntax:** **Intra-sentential mixing** of Punjabi matrix grammar/function words (e.g., *da, di, de, vich, layi, kiven, kithon, ki, hai, aa, chahida*) with English academic/domain nouns, verbs, or phrases (e.g., *admission, deadline, fee receipt, reappear form, hostel allotment, placement drive, CGPA cutoff*).
- **Minimum Mixing Criterion:** Must contain at least **one English content word/phrase** AND at least **two Punjabi grammatical/lexical tokens** (so purely English queries are excluded).
- **Example (`Admission`):** *"B.Tech admission layi last date ki hai?"*

## 2. Automated Pre-Check Rules
1. `gurmukhi`: `latin_char_count == 0` and `gurmukhi_char_ratio >= 0.70` (excluding spaces/digits/punctuation).
2. `romanized`: `gurmukhi_char_count == 0` and passes manual/lexicon check for absence of English domain content words (except standardized degree/exam acronyms like `B.Tech`, `CGPA`, `NOC`).
3. `code_mixed`: `gurmukhi_char_count == 0`, contains $\ge 1$ English content word and $\ge 2$ Punjabi tokens.
