# Demo Split Provenance

These files are deterministic synthetic fixtures, not a biological benchmark.

- Generator seed: `20261025`
- Sequence alphabet: `ACGT`
- Sequence length: 100 nt
- Rows: train=12, dev=4, test=4; each split contains both labels
- Splits are disjoint by exact sequence; duplicate generation was rejected

Regenerate with Python `random.Random(20261025)`, drawing unique 100-nt
sequences in train, dev, then test order and alternating labels 0/1 within
each split.
