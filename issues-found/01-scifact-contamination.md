# SciFact contamination concern

## Symptom
EmbeddingGemma 2 scores 85.3 nDCG@10 on SciFact versus Qwen 69.8, driving the macro win (`writeup.md`, `results/paired_differences.csv`).

## Evidence
Without SciFact, NFCorpus is Gemma +0.5 while ArguAna is Qwen +8.8, so the overall sign flips. There are only three datasets, and query-bootstrap intervals do not cover domain-selection uncertainty. The CPU speed arm did not run.

## Root cause
SciFact likely appeared in an embedding training mix; at minimum it is an extreme, outcome-dominating dataset. The writeup also describes nDCG/recall point differences as a percent of documents, which is not what those metrics mean.

## Fix/status
Open. The draft must state the contamination concern and that Qwen wins when SciFact is excluded. Say “points,” not “percent more documents,” and keep speed inconclusive.
