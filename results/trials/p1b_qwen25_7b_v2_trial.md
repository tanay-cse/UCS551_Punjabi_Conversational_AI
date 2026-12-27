# Local Comparison Run `TRIAL_QWEN25_7B_V2_20261223_01` (`PENDING` Human Review)

- **Model:** `ollama:qwen2.5:7b-instruct-q4_K_M@845dbda0ea48ed74` (params=`7.6B`, quant=`Q4_K_M`, size=`4.36 GB`)
- **Prompt Version:** `prompt_rewrite_v2.0` (few-shot refs: `G010`, `G019`, `G039`)
- **Options:** `{"temperature": 0.2, "seed": 42, "num_ctx": 2048, "num_predict": 160}`

| ID | Group | Src → Target | Generated Candidate | Auto QA v2 | Time (s) |
| :--- | :---: | :---: | :--- | :--- | :---: |
| CAND_Q25V2_01 | G001 | `gurmukhi → romanized` | is university degree liye apli karn vaastae ghatto-ghatt vidiak yogta aur kine pratisht nambar logunday? | `potential_hindi_drift(tokens=aur,liye); romanized_missing_punjabi_indicators(1)` | 38.8 |
| CAND_Q25V2_02 | G001 | `gurmukhi → code_mixed` | tareekh ke baad application karne ke liye kyun kyun yoga tayi hai aur kitne percentage number logi layi hai? | `potential_hindi_drift(tokens=aur,kitne,liye)` | 4.5 |
| CAND_Q25V2_03 | G002 | `romanized → gurmukhi` | ਕੀ ਪ੍ਰਤਿਭਾ ਪੰਥਿਵਾਂ ਵਿੱਚ ਮੇਰਾ ਐਹ ਸਕੋਰ ਦਾਖ਼ਲਾ ਕਰਨ ਵਾਂਟੇ ਕੱਫਿ ਹੈ? | `PASS` | 6.8 |
| CAND_Q25V2_04 | G002 | `romanized → code_mixed` | Ki entrance exam vich meri eh score admission layi qualify karna vaaste kafi hai? | `PASS` | 3.9 |
| CAND_Q25V2_05 | G003 | `code_mixed → gurmukhi` | ਨੂੰ ਦਾਖ਼ਲਾ ਕਰਨ ਵਾਲੇ ਕ੍ਰਮਣ ਅ pplication ਦੇ ਲਈ ਸ਼ੁਰੂਆਤ ਕਰਨ ਦਾ ਅਠੇਤਰ ਕਿਵੇਂ ਹੈ? | `gurmukhi_contains_non_acronym_latin(1)` | 6.8 |
| CAND_Q25V2_06 | G003 | `code_mixed → romanized` | newa student dakhla rakhna submit karan di last date ki hai? | `PASS` | 3.8 |

- **Total Inference Time:** `64.6 s`
- **GPU Memory Snapshot:** `4980 MiB, 6144 MiB`
- **System RAM Snapshot:** `10.89/23.78 GB used (12.89 GB free)`
