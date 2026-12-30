# NewsFuse

Several articles about one event go in. One short summary comes out, without repeats, and every sentence shows which
article it came from. If two articles disagree on a number, NewsFuse says so.

![The web page: a summary whose sentences are linked to the articles below it](docs/screenshot.png)

## Results

All 5,093 clusters of the Multi-XScience test set, 110-word summaries. No setting was tuned on the test set.

| System | ROUGE-1 | ROUGE-2 | ROUGE-L | Repeated word pairs % | ms per cluster |
|---|--:|--:|--:|--:|--:|
| Lead (first sentences) | 29.49 | 4.97 | 25.73 | 4.84 | 0.05 |
| TextRank | 30.82 | 5.76 | 26.44 | 7.20 | 1.83 |
| LexRank | 30.95 | 5.88 | 26.87 | 8.43 | 1.68 |
| LexRank + MMR | 31.27 | 5.84 | 27.09 | 5.91 | 1.76 |
| Submodular selection | 31.44 | 5.80 | 27.18 | 5.35 | 1.90 |
| **Learned selector** | 32.36 | 6.29 | 28.31 | 4.80 | 14.1 |
| **Learned selector, main document known** | **32.50** | **6.38** | **28.38** | 4.76 | 15.3 |
| Oracle (sees the human summary) | 40.84 | 11.37 | 34.59 | 3.36 | |

ROUGE-2 is 28% above Lead and 8.5% above LexRank. The 95% bootstrap interval of the gain over LexRank is
[+0.41, +0.58] for ROUGE-2 and [+1.42, +1.67] for ROUGE-1.

Fact checker, on errors injected into sentences from the same test set:

| Sentences | Number | Flagged |
|---|--:|--:|
| Faithful, but shortened (false alarms) | 25,458 | 0.2% |
| Number that is in no source | 3,092 | 100% |
| Number taken from elsewhere in the sources | 2,765 | 91.0% |
| Name that is in no source | 8,935 | 97.6% |
| Name taken from elsewhere in the sources | 8,784 | 90.9% |
| Negation added or removed | 12,694 | 99.7% |

### What these numbers do not show

- **They are for scientific text, not news.** Multi-XScience asks for the related-work paragraph of a paper, given its
  abstract and the abstracts it cites. The news dataset Multi-News is supported (see below) but not measured yet.
- They should not be compared directly with ROUGE in papers, which use another ROUGE script and other lengths.
- The injected errors are simple. The checker does not understand free paraphrase, and real model errors are harder.
- The optional rewriting stage has been run only with a tiny test model. It has no quality result.

## Run it

```sh
git clone https://github.com/PrathamShah15/newsfuse && cd newsfuse
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[serve]"

newsfuse serve                                      # web page on http://127.0.0.1:8000
newsfuse summarize a.txt b.txt c.txt --words 80     # one article per file; add --json for all details
```

Trained models are included (3 MB). There is no GPU or download needed.

```sh
newsfuse benchmark --split test      # the first table; downloads the data set, about 3 minutes on 2 cores
newsfuse factcheck --split test      # the second table
newsfuse train --background          # trains everything again, about 6 minutes
newsfuse benchmark --multinews test.src.cleaned test.tgt   # Multi-News, from the files of its authors
pip install -e ".[dev]" && pytest    # tests
```

## How it works

1. **Split and clean.** Articles become sentences. Reprinted copies of an article are ignored.
2. **Graph.** Sentences are linked by TF-IDF and LSA similarity. PageRank finds the central ones.
3. **Select.** A LightGBM model predicts how much new content each sentence would add to the summary written so far,
   from 37 features of the sentence and 8 of the draft. The best one is added, and the model is asked again.
4. **Shorten.** Filler and brackets go. "Officials said" stays, since without it a claim would read as a fact.
5. **Check.** Names, numbers and negations are compared with the sources, and the sources with each other.
6. **Rewrite (optional).** `--rewrite facebook/bart-large-cnn` rephrases the result. Rewritten sentences that fail the
   check are dropped.

PageRank, ROUGE, MMR and submodular selection are written from scratch and tested against networkx and Google's
`rouge-score`. [docs/DESIGN.md](docs/DESIGN.md) explains the decisions, the experiments that did not help, and the bugs.

## Files

| File | Content |
|---|---|
| `text.py`, `data.py`, `rouge.py` | sentences and tokens, data sets, ROUGE |
| `graph.py`, `select.py`, `background.py` | PageRank, selection under a word budget, IDF and LSA |
| `features.py`, `ranker.py` | the learned selector and its training |
| `factcheck.py`, `corrupt.py`, `compress.py` | fact checker, its test-set builder, sentence shortening |
| `pipeline.py`, `rewrite.py` | everything together, optional rewriting |
| `cli.py`, `api.py`, `assets/` | command line, web service, page and trained models |
| `evaluate.py`, `baselines.py` | benchmark, confidence intervals, reference systems |

## Data

The models are trained on [Multi-XScience](https://github.com/yaolu/Multi-XScience) (Lu, Dong and Charlin, EMNLP 2020;
MIT licence), downloaded at a fixed commit and checked by SHA-256. The example articles are invented.
