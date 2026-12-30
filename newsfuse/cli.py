"""Command line: newsfuse summarize | benchmark | factcheck | train | serve."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _summarize(args: argparse.Namespace) -> int:
    from .pipeline import summarize

    if args.files == ["-"]:
        documents = [d for d in sys.stdin.read().split("\n---\n") if d.strip()]
    else:
        documents = [Path(f).read_text(encoding="utf-8") for f in args.files]
    rewriter = None
    if args.rewrite:
        from .rewrite import Seq2SeqRewriter

        rewriter = Seq2SeqRewriter(args.rewrite, args.words)
    result = summarize(documents, args.words, rewriter=rewriter, shorten=not args.verbatim)
    if args.json:
        print(json.dumps(result.as_dict(), ensure_ascii=False, indent=2))
        return 0
    for s in result.sentences:
        where = sorted({s.document, *s.also_in}) if s.document >= 0 else []
        print(s.text + (f" [{', '.join(str(d + 1) for d in where)}]" if where else ""))
    for f in result.findings:
        print(f"! {f.kind}: {f.text} - {f.note}", file=sys.stderr)
    for copy, original in result.copies.items():
        print(f"! article {copy + 1} repeats article {original + 1} and was ignored", file=sys.stderr)
    return 0


def _clusters(args: argparse.Namespace):
    from . import data

    if args.multinews:
        return data.load_multinews(*args.multinews, args.limit), "Multi-News"
    if args.jsonl:
        return data.load_jsonl(args.jsonl, args.limit), Path(args.jsonl).name
    return data.load_xscience(args.split, args.limit), f"Multi-XScience {args.split}"


def _benchmark(args: argparse.Namespace) -> int:
    from .baselines import lead, oracle, random_sentences
    from .evaluate import bootstrap_difference, evaluate, markdown
    from .ranker import LearnedSummarizer
    from .systems import GraphSummarizer

    clusters, name = _clusters(args)
    main_document = not (args.multinews or args.jsonl)
    systems = {
        "Random": random_sentences,
        "Lead": lead,
        "TextRank": GraphSummarizer("textrank", "cluster", "greedy"),
        "LexRank": GraphSummarizer("lexrank", "cluster", "greedy"),
        "LexRank + MMR": GraphSummarizer(),
        "Submodular": GraphSummarizer("lexrank", "corpus", "submodular", diversity=1.0),
        "Learned": LearnedSummarizer(),
    }
    if main_document:
        systems["Learned, main document known"] = LearnedSummarizer(main_document=True)
    systems["Oracle (sees the reference)"] = oracle
    results = {}
    for label, system in systems.items():
        results[label] = evaluate(label, system, clusters, args.words, args.workers)
        print(results[label].row(), file=sys.stderr, flush=True)
    best = "Learned, main document known" if main_document else "Learned"
    pairs = [(best, "Lead"), (best, "LexRank"), (best, "LexRank + MMR"), ("Learned", "LexRank + MMR")]
    rows = [r.row() for r in results.values()]
    lines = [f"{name}, {len(clusters)} clusters, {args.words} words", "", markdown(rows), ""]
    lines += ["| Difference | ROUGE-1 | ROUGE-2 | ROUGE-L |", "|---|--:|--:|--:|"]
    differences = []
    for a, b in dict.fromkeys(pairs):
        cells = [bootstrap_difference(results[a], results[b], metric) for metric in range(3)]
        differences.append({"a": a, "b": b, "rouge1_rouge2_rougeL": [[round(x, 3) for x in c] for c in cells]})
        shown = " | ".join(f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]" for m, lo, hi in cells)
        lines.append(f"| {a} - {b} | {shown} |")
    print("\n".join(lines))
    if args.out:
        payload = {"data": name, "clusters": len(clusters), "words": args.words, "systems": rows}
        Path(args.out).write_text(json.dumps({**payload, "differences": differences}, indent=2) + "\n")
    return 0


def _factcheck(args: argparse.Namespace) -> int:
    from .corrupt import measure

    clusters, name = _clusters(args)
    rows = measure(clusters)
    print(f"{name}, {len(clusters)} clusters\n\n| Sentences | Number | Flagged % |\n|---|--:|--:|")
    for kind, row in rows.items():
        print(f"| {kind.replace('_', ' ')} | {row['cases']} | {row['flagged']} |")
    if args.out:
        Path(args.out).write_text(
            json.dumps({"data": name, "clusters": len(clusters), "rows": rows}, indent=2) + "\n"
        )
    return 0


def _train(args: argparse.Namespace) -> int:
    from .background import Background
    from .data import load_xscience
    from .ranker import train
    from .text import content_tokens

    clusters = load_xscience("train", args.limit)
    if args.background:
        unique = dict.fromkeys(s for c in clusters for s in c.sentences)
        Background.fit(content_tokens(s) for s in unique).save()
    train(clusters, workers=args.workers)
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("newsfuse.api:app", host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="newsfuse", description="Summarize several articles about one event.")
    commands = parser.add_subparsers(required=True)

    p = commands.add_parser("summarize", help="summarize text files, one article per file")
    p.add_argument("files", nargs="+", help='text files, or "-" for standard input with "---" lines between articles')
    p.add_argument("--words", type=int, default=110, help="length limit (default: 110)")
    p.add_argument("--json", action="store_true", help="print everything, including sources and checks")
    p.add_argument("--verbatim", action="store_true", help="do not shorten sentences")
    p.add_argument(
        "--rewrite", metavar="MODEL", help="rephrase with a Hugging Face model, e.g. facebook/bart-large-cnn"
    )
    p.set_defaults(run=_summarize)

    for name, run, text in (
        ("benchmark", _benchmark, "compare all systems by ROUGE"),
        ("factcheck", _factcheck, "measure the fact checker on injected errors"),
    ):
        p = commands.add_parser(name, help=text)
        p.add_argument("--split", choices=["train", "val", "test"], default="test")
        p.add_argument("--multinews", nargs=2, metavar=("SRC", "TGT"), help="use Multi-News text files instead")
        p.add_argument("--jsonl", help="use a JSON-lines file instead")
        p.add_argument("--limit", type=int, help="use only the first clusters")
        p.add_argument("--words", type=int, default=110)
        p.add_argument("--workers", type=int, default=2)
        p.add_argument("--out", help="also write the results as JSON")
        p.set_defaults(run=run)

    p = commands.add_parser("train", help="train the learned ranker again")
    p.add_argument("--background", action="store_true", help="also fit IDF weights and LSA vectors again")
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=2)
    p.set_defaults(run=_train)

    p = commands.add_parser("serve", help="start the web page and API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(run=_serve)

    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
