# Design notes

## Problem

Given documents about one subject and a limit of *B* words, choose sentences that cover what matters and do not repeat
each other. Repetition is the difference from single-document summarization: the central sentences of five reports about
one flood all say that there was a flood. Plain LexRank shows it: 8.4% of its word pairs are repeats.

## Graph ranking

Sentences are nodes. Edges are cosine similarities of TF-IDF vectors, cut off below 0.1. PageRank with damping 0.85 gives
the stationary probability of a walk over similar sentences:

    r = d (r P + r_isolated p) + (1 - d) p

`P` is the row-normalized weight matrix and `p` the jump distribution. Sentences without neighbours pass their rank to
`p`, so ranks sum to 1. Power iteration stops when the change is below 1e-10.

## Selection

- **MMR** takes the best `t * score - (1 - t) * similarity to the summary`. Scores are scaled to [0, 1], so the
  lowest-ranked sentence gets 0. In small clusters a near copy could then still win, so sentences more than 0.7
  similar to the draft are excluded.
- **Submodular** selection maximizes coverage plus the square root of the reward per group of similar sentences. The
  function is monotone submodular. Under a limit on the number of sentences, greedy selection reaches at least
  1 - 1/e of the optimum; the test compares it with exhaustive search. With a word limit this simple greedy has no
  such guarantee.

## Learned selector

Scoring sentences first and removing repeats later treats two linked problems as separate. The selector instead learns the
marginal gain, asked again after each choice:

    gain(s | draft) = (new reference words + 3 * new reference word pairs) / words in s

Training has two rounds on two halves of the training split. A base model learns the gain for the empty draft. It then
writes summaries for the second half, and each step becomes a decision: all remaining sentences, 8 features of the draft
(similarity to it, share of new words and pairs, words left, ...) and their true gains. The second model learns from
2.3 million candidates in 94,000 decisions. Separate halves make it see drafts with realistic mistakes.

- Targets are centered within each decision. Only the order matters, and otherwise the model spends its effort on
  predicting which clusters are easy.
- Length limits vary between 60 and 200 words in training, so one model serves different limits.
- In Multi-XScience, document 0 is special. News has no such document. Those features are hidden in half of the
  training clusters, and the same model works for both: 32.36 without and 32.50 ROUGE-1 with them.

## What the experiments showed (validation split)

These are the runs that led to the design. The first four rows use 2,000 clusters, the others the first 2,500.

| Change | ROUGE-1 | ROUGE-2 | Decision |
|---|--:|--:|---|
| LexRank, TF-IDF similarity | 31.03 | 5.70 | |
| LexRank, LSA similarity | 30.29 | 5.25 | LSA kept only as a feature |
| LexRank, preferring early sentences | 30.77 | 5.53 | no gain over 30.75 / 5.49 without (mixed similarity) |
| LexRank + MMR | 31.36 | 5.72 | default for the graph system |
| Learned, one score per sentence, then MMR | 32.11 | 6.13 | |
| Learned, marginal gain, targets not centered | 32.36 | 6.20 | |
| Learned, marginal gain, centered | 32.42 | 6.26 | |
| ... with varying limits and hidden features | 32.37 | 6.17 | shipped; more general |
| ... with 900 instead of 400 trees | 32.36 | 6.20 | no gain, twice the size |
| Shortening sentences before selection | 32.37 | 6.16 | kept for readability, not for ROUGE |

## Evaluation

- ROUGE is computed by `rouge.py`, equal to Google's `rouge-score` on random and real summaries. A first version
  dropped unmatched words on both sides to save time. That changed how ties in the longest common subsequence are broken
  and gave slightly different ROUGE-L values; the comparison test found it.
- Confidence intervals resample clusters 10,000 times and use paired differences.
- **Leakage.** No test paper is a training paper. One reference text and 52 clusters share a sentence with training
  references. Without them the scores stay the same (32.49 / 6.38 / 28.37).

## Fact checker

A number or name must be in a source, and at least half of its nearest content words must be around it there. The second
rule catches "200 injured" when the sources say "200 evacuated". Negations are compared by the word that follows them.
Numbers in different articles conflict when they count the same unit and share two topic words; names and dates do not
count as topic, since every report of an event shares them.

Running the checker on sentences copied from the sources, where any warning is wrong, exposed tokenizer errors: the "3"
in "3D", "VAE" in "beta-VAE", "CIFAR10" before a comma. It now raises 0 warnings on 13,413 copied sentences.

Known gaps: a wrong number that belongs to the same sentence, a wrong word that is neither name nor number, and free
paraphrase. The injected errors and the checker have the same author, so the detection rates are an upper estimate.

## A bug worth remembering

Training stopped forever in its second round. LightGBM had started OpenMP threads in the main process, and forked workers
inherited locks held by threads that did not exist in them. Workers are now spawned, and a test covers it.

## Next steps

Measure on Multi-News, replace LSA by sentence embeddings, and measure the rewriting stage with BART. All three need
downloads that were not available when this was built.
