# Local Comparison Run `TRIAL_QWEN3_4B_V2_20261223_01` (`PENDING` Human Review)

- **Model:** `ollama:qwen3:4b-instruct-2507-q4_K_M@0edcdef34593eac1` (params=`4.0B`, quant=`Q4_K_M`, size=`2.33 GB`)
- **Prompt Version:** `prompt_rewrite_v2.0` (few-shot refs: `G010`, `G019`, `G039`)
- **Options:** `{"temperature": 0.2, "seed": 42, "num_ctx": 2048, "num_predict": 160}`

| ID | Group | Src → Target | Generated Candidate | Auto QA v2 | Time (s) |
| :--- | :---: | :---: | :--- | :--- | :---: |
| CAND_Q3V2_01 | G001 | `gurmukhi → romanized` | Is university degree liye apply karan wasta gharo-gharoo vidyaik yogta aur kinni percent number loddindae han? | `potential_hindi_drift(tokens=aur,liye)` | 6.9 |
| CAND_Q3V2_02 | G001 | `gurmukhi → code_mixed` | Is university degree liye apply karan vich kisne minimum academic qualification da diye hain aur kitne percentage number lagda hain? | `potential_hindi_drift(tokens=aur,hain,kitne,liye)` | 3.3 |
| CAND_Q3V2_03 | G002 | `romanized → gurmukhi` | ਕੀ ਮੈਂ ਇੰਟਰਨ ਏਕਸਾਮ ਵਿੱਚ ਮੈਂ ਕਿਤੇ ਸਕੋਰ ਦੇ ਕੇ ਅੰਤਰਿਕ ਦਾਖਲਾ ਲਈ ਕਿਤੇ ਹੈ? | `PASS` | 4.8 |
| CAND_Q3V2_04 | G002 | `romanized → code_mixed` | Ki entrance exam vich mera eh score admission layi qualify karan vaaste kafi hai? | `exact_source_copy` | 3.2 |
| CAND_Q3V2_05 | G003 | `code_mixed → gurmukhi` | ਨਵ ਸਟੂਡੈਂਟ ਦਾ ਦਾਖਲਾ ਅਪਲਿਕੇਸ਼ਨ ਸਬਮਿਟ ਕਰਨ ਦੀ ਅਖਿਰ ਤਾਰੀਖ ਕੀ ਹੈ? | `PASS` | 4.7 |
| CAND_Q3V2_06 | G003 | `code_mixed → romanized` | New student admission application submit karan di last date ki hai? | `exact_source_copy` | 3.0 |

- **Total Inference Time:** `25.8 s`
- **GPU Memory Snapshot:** `3691 MiB, 6144 MiB`
- **System RAM Snapshot:** `11.53/23.78 GB used (12.25 GB free)`
