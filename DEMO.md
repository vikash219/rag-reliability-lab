# Demo walkthrough (2–3 minutes)

- [Live application](https://vikash219.github.io/rag-reliability-lab/)
- [50-second captioned walkthrough (MP4)](https://github.com/vikash219/rag-reliability-lab/releases/download/v0.2.1-preview/RAG_Reliability_Lab_Demo.mp4)

The video captures the lexical dashboard, answer audit, and browser-only playground. The full walkthrough below also includes the neural experiment when a report is available.

1. Open the dashboard: explain the 5,183 real abstracts and 300 test queries.
2. Compare lexical vs neural runs, select Recall and nDCG, then explain
   why a higher recall need not mean a better ranking.
3. Choose a method; filter "Missing from candidate pool" or "Below cutoff".
   Inspect a real query ID and its ranked and labelled document IDs.
4. Open the answer audit; explain SQuAD sampling, abstention, and why merely
   quoting a source doesn't establish correctness.
5. In the local playground, run the sample warranty question. Inspect answer
   and exact quotes. Ask an unrelated question and show abstention.
6. Close with the GitHub repository, reproducibility instructions, limitations,
   and practical applications: diagnose search errors and build regression tests.

Do not claim enterprise production data, clinical validity, certified
hallucination detection, or a measured LLM result unless actually tested.
