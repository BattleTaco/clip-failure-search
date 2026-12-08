"""Command line.

    clip-failure-search index  PHOTOS/
    clip-failure-search search PHOTOS/ --examples failures/ --k 100 --csv picks.csv --copy-to to_label/
    clip-failure-search search PHOTOS/ --looks-like "a pickup truck at night"
    clip-failure-search app    PHOTOS/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .embed import list_images


def _progress(done, total):
    print(f"\r  embedded {done}/{total}", end="" if done < total else "\n", file=sys.stderr, flush=True)


def _examples(args) -> list[Path]:
    out = []
    for e in args.examples or []:
        p = Path(e)
        out += list_images(p) if p.is_dir() else [p]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="clip-failure-search",
                                 description="Find more images like the ones your model gets wrong.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("index", help="embed every image under a folder (cached, incremental)")
    a.add_argument("pool")

    s = sub.add_parser("search", help="find pool images that look like the examples")
    s.add_argument("pool")
    s.add_argument("--examples", nargs="*", help="example images or folders (for instance, misclassified images)")
    s.add_argument("--looks-like", default="", help="optional description to steer toward; separate several with ';'")
    s.add_argument("--not-like", default="", help="optional descriptions to steer away from (needs --looks-like)")
    s.add_argument("--k", type=int, default=50)
    s.add_argument("--per-example", action="store_true", help="rank by the closest example instead of their mean")
    s.add_argument("--dedup", type=float, default=None, help="skip results this similar to an earlier one, e.g. 0.95")
    s.add_argument("--csv", default=None, help="write ranked results here")
    s.add_argument("--copy-to", default=None, help="copy the results into this folder, ranked")

    g = sub.add_parser("app", help="open the web app")
    g.add_argument("pool", nargs="?", default="")
    g.add_argument("--port", type=int, default=7860)
    g.add_argument("--share", action="store_true", help="make a temporary public Gradio link")

    args = ap.parse_args(argv)
    if args.cmd == "app":
        from .app import launch
        launch(args.pool, port=args.port, share=args.share)
        return

    from .core import copy_results, run_search, write_csv
    from .embed import Clip, Index

    clip = Clip()
    print(f"indexing {args.pool} on {clip.device}", file=sys.stderr)
    index = Index.build(args.pool, clip, progress=_progress)
    print(f"{len(index)} images indexed", file=sys.stderr)
    if args.cmd == "index":
        return
    ex = _examples(args)
    if not ex and not args.looks_like:
        ap.error("give --examples or --looks-like")
    results = run_search(clip, index, ex, k=args.k, looks_like=args.looks_like, not_like=args.not_like,
                         per_example=args.per_example, dedup=args.dedup)
    for i, (p, sc) in enumerate(results, 1):
        print(f"{i:4d}  {sc:.3f}  {p}")
    if args.csv:
        print("wrote", write_csv(results, args.csv), file=sys.stderr)
    if args.copy_to:
        print("copied to", copy_results(results, args.copy_to), file=sys.stderr)


if __name__ == "__main__":
    main()
