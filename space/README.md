---
title: CLIP Failure Search
emoji: 🔎
colorFrom: blue
colorTo: green
sdk: static
pinned: false
license: mit
short_description: Find unlabeled images that look like your model's failures
tags:
  - clip
  - active-learning
  - data-curation
  - computer-vision
  - transformers.js
---

# CLIP failure search

Drop in a few images your model gets wrong, and this ranks a pool of 165 unlabeled vehicle photos by
CLIP similarity to them, so you know what to label next. It runs entirely in your browser with
transformers.js; nothing you add is uploaded.

Plain nearest-neighbour search in CLIP space is the variant that did best in a pre-registered study:
[clip-hard-example-mining](https://github.com/BattleTaco/clip-hard-example-mining)
([doi:10.5281/zenodo.24983331](https://doi.org/10.5281/zenodo.24983331)). To run it on your own
folders (CLI, local web app, Python API):
[github.com/BattleTaco/clip-failure-search](https://github.com/BattleTaco/clip-failure-search).

The pool is embedded ahead of time in Python with the study's pinned CLIP ViT-B/32 weights
(`space/build.py` in the GitHub repo). Photos are from Wikimedia Commons under CC0, public domain or
CC BY 2.0 to 4.0; each result links to its source page with author and licence, and `CREDITS.csv`
lists every photo.
