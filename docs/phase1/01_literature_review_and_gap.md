# Phase 1.1: Focused Literature Review and Research Gap

## 1. Research Context
Punjabi is spoken by over 100 million speakers globally, yet it remains a low-resource language in Conversational AI—particularly for domain-specific, task-oriented student assistance. A defining characteristic of written Punjabi in digital communication is **orthographic and linguistic fragmentation**:
1. **Gurmukhi (`U+0A00–U+0A7F`):** Standard abugida script used in Indian Punjab for formal education, official notices, and regional news.
2. **Shahmukhi (Perso-Arabic):** Used primarily in Pakistani Punjab (out of scope for this project, which focuses on Indian university student assistance where Gurmukhi and Latin scripts dominate).
3. **Romanized Punjabi (Latin script):** Informal phonetic spelling in ASCII/Latin characters without standardized orthography (e.g., *tusi / tussi / toosi*, *kive / kiven / kiwen*).
4. **Punjabi-English Code-Mixed:** Intra-sentential mixing of English academic/technical vocabulary with Punjabi matrix grammar (e.g., *"reappear exam da form kithon bharna hai?"*).

## 2. Summary of Related Work
- **Punjabi Text Classification & Code-Mixed Corpora:** Existing Punjabi NLP studies largely target news categorization, sentiment analysis, offensive language detection, or token-level language identification on social media corpora (e.g., 80k–150k token social media datasets). These datasets typically lack parallel multi-representation alignment for the same underlying user intent.
- **Cross-Script & Multilingual Transfer:** Multilingual transformer benchmarks (e.g., MASSIVE, MuRIL, XLM-RoBERTa) and recent safety/alignment evaluations (e.g., PunjabiSafetyBench) document a pronounced **"Script Gap"**: models performing well in Gurmukhi or English degrade sharply when identical semantic content appears in Romanized or code-mixed forms. Existing mitigations generally rely on heavy pretrained transformers or neural transliteration pipelines.
- **University & Educational Chatbots:** Institutional chatbot literature (IEEE/Springer) frequently evaluates classical ML baselines (Naive Bayes, Logistic Regression, Decision Trees, Random Forests) on monolingual English or high-resource FAQ datasets, often reporting 85%–96% accuracy in-domain without testing cross-script transfer or representation-shift robustness.
- **Lightweight Feature Representations:** Prior work on morphologically rich and unstandardized regional languages shows that **character n-grams** (e.g., 3–5 grams) capture subword roots and tolerate phonetic spelling noise better than word-level Bag-of-Words (BoW) or TF-IDF, which suffer from out-of-vocabulary (OOV) sparsity.

## 3. Verified Research Gap (Scoped & Honest)
We do **not** claim world-first novelty. Rather, we identify a specific, under-evaluated empirical gap at the intersection of low-resource Punjabi Conversational AI and lightweight model design:
1. **Lack of Parallel-Group Multi-Representation Intent Data:** Few public university-assistance intent datasets provide *meaning-equivalent triplets* across Gurmukhi, Romanized Punjabi, and Punjabi-English code-mixed text under a shared `base_query_id` to isolate script/representation effects from topic drift.
2. **Controlled Cross-Representation Diagnostics for Lightweight Models:** While transformer-based cross-script transfer is actively studied, there is limited controlled evidence on how **traditional ML (KNN, Decision Tree, Random Forest, Naive Bayes)** and **scratch-implemented NumPy DNNs** behave across a **3×3 cross-representation transfer matrix** when trained on BoW vs. TF-IDF and word-level vs. character-level features.
3. **Mechanistic Failure Analysis:** Accuracy alone hides *why* cross-script transfer fails. Measuring **vocabulary coverage (OOV rate)** and **all-zero feature vector rates** alongside equal-budget single-representation vs. mixed-representation training provides a concrete, mechanistic explanation of lightweight classifier generalization.

## 4. Research Questions
- **RQ1 (3×3 Cross-Representation Transfer):** How severely do lightweight ML and scratch-DNN intent classifiers degrade when trained on one linguistic representation and evaluated on unseen representations of the same domain?
- **RQ2 (Word vs. Character Features):** To what extent do character-level n-gram features mitigate OOV sparsity, all-zero feature vectors, and orthographic variance compared to word-level BoW/TF-IDF?
- **RQ3 (Equal-Budget Single vs. Mixed Training):** Under an identical training budget (same `base_query_id` count and balanced class distribution), does mixed-representation training improve cross-representation robustness without sacrificing in-domain accuracy?
