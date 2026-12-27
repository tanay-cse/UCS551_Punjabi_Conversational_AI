# Local Rewrite Run `TRIAL_QWEN3_4B_20261223_01` (`PENDING` Human Review)

- **Model:** `ollama:qwen3:4b-instruct-2507-q4_K_M@0edcdef34593eac1`
- **Prompt Version:** `prompt_rewrite_v1.0`
- **Source Dataset:** `data\raw\pilot_hybrid_human_base_v1.csv`
- **Groups Selected:** `3` (Expected candidates: `6`)

| ID | Group | Intent | Src → Target | Generated Candidate | Auto QA | Time (s) |
| :--- | :---: | :---: | :---: | :--- | :--- | :---: |
| CAND_Q3T01 | G001 | Admission | `gurmukhi → romanized` | For admission to this university degree, what is the minimum academic qualification required and what percentage is needed? | `PASS` | 80.3 |
| CAND_Q3T02 | G001 | Admission | `gurmukhi → code_mixed` | Punjab university degree ke liye apply karnay ke liye kamse kam academic qualification aur kitne percentage chahiye? | `code_mixed_few_punjabi_tokens(0)` | 3.3 |
| CAND_Q3T03 | G002 | Admission | `romanized → gurmukhi` | ਕਿ ਇੰਟਰਨਸ ਏਕਸਾਮ ਵਿਚ ਮੇਰਾ ਇਹ ਸਕੋਰ ਅੱडਮੀਸ਼ਨ ਲਈ ਕਿਹੜਾ ਹੈ ਪੂਰਾ ਹੋਇਆ ਹੈ? | `PASS` | 4.6 |
| CAND_Q3T04 | G002 | Admission | `romanized → code_mixed` | Ki entrance exam vich mera eh score admission layi qualify karan vaaste kafi hai? | `PASS` | 3.1 |
| CAND_Q3T05 | G003 | Admission | `code_mixed → gurmukhi` | ਨਵ ਸਟੂਡੈਂਟ ਅਦਮੀਸ਼ਨ ਐਪ੍ਲੀਕੇਸ਼ਨ ਸਬਮਿਟ ਕਰਨ ਦੀ ਲਾਸਟ ਦੇਟ ਹੈ? | `PASS` | 4.3 |
| CAND_Q3T06 | G003 | Admission | `code_mixed → romanized` | Is there a last date to submit a new student admission application? | `PASS` | 2.9 |

- **Total Candidates:** `6`
- **Total Inference Time:** `98.6 s`
