# HeCBench Ontology

This directory is reserved for benchmark taxonomy records and derived search
indexes. Follow `../agent_instrcution_codex_taxonomy.md` when generating or
updating ontology files.

Expected layout:

```text
ontology/
  schema/
  benchmarks/
  indexes/
  tracking/
```

`ontology/benchmarks/<benchmark>.yaml` should be the source of truth for each
logical benchmark. Files in `ontology/indexes/` should be regenerated from
those benchmark records.

`ontology/tracking/` stores restart-safe worklists, status events, subagent
assignments, and per-benchmark checkpoints.

