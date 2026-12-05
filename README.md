# Semantic Planner

An Obsidian plugin that lays notes out on a canvas by semantic similarity, using
embeddings computed locally in the browser. Prototype, under development.

## What it does

- Embeds vault notes with `Xenova/multilingual-e5-small` via `@xenova/transformers`,
  so no note text leaves the machine
- Classifies each note against user-defined anchors, clusters the rest with k-means,
  and writes the result as an Obsidian `.canvas` file
- Caches document embeddings in the plugin's data file so unchanged notes are not re-embedded between runs

## Performance work

Building a canvas over a 309-note vault (269 of them embedded) took 2-3 minutes.
Rather than guess, I timed each pipeline stage with `performance.now()` and tested
two hypotheses:

| Hypothesis | Result |
| --- | --- |
| The O(n^2) pairwise similarity pass dominates | Rejected: 36,046 pair comparisons took 6-8 ms |
| Model initialisation dominates | Rejected |

Both were wrong. Of a 163.19 s run, **161.94 s was embedding**, and over 99% of that
work re-embedded notes that had not changed since the previous run.

That result is what `embedding-cache.ts` exists for. Each note's entry is checked in two steps:

1. **Fast path**: same path, `mtime`, `size` and embedding signature (model ID, engine version,
   preprocessing version, dimensions, input prefix, pooling, normalisation) → reuse the stored vector.
2. **Content path**: if the fast path misses, hash the preprocessed text (SHA-256) and reuse any cached
   vector with the same hash and signature. A note that was only touched, synced or moved is not re-embedded.

Only notes that miss both are sent to the model. Stored vectors are validated on read (length, finite
values, unit norm); a corrupted entry is re-embedded instead of stopping the run, and entries for deleted
notes are dropped. The policy is covered by unit tests in `tests/` (`npm test`).

### After the cache

Re-measured on 2026-12-05 in the same vault, using the per-stage timings the
plugin prints to the developer console:

| Condition | Total | Notes |
| --- | --- | --- |
| Before the cache (cold) | 163.19 s | 269 notes embedded on every run |
| No changes | 0.37 s | 0 notes re-embedded, about 440x faster |
| 1 note changed | 1.22 s | 0.86 s embedding with the model already loaded |
| 6 notes added | 3.61 s | 0.54 s per note |

The vault had 311-317 notes at the time (271-277 embedded), close to the 309 / 269 of the first
measurement. The remaining fixed cost is embedding the anchor descriptions, about 0.2 s per run,
which are not cached yet.

## Build

```
npm install
npm run build     # production bundle to main.js
npm run dev       # watch mode
npm test          # cache policy unit tests (vitest)
```

`main.js` is a build artifact and is not committed.

## Status

Not published to the Obsidian community plugin marketplace.
