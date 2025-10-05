
# ReasonLite Pack Format

**Schema:** `reasonlite.pack@0.1.0`

```
pack.json
manifest/
  run_manifest.json
  policy.json
  CONFIG_SNAPSHOT.json
artifacts/
  metrics.jsonl
  examples_debug.jsonl
  compression_metrics.jsonl
  trace_budget_report.json
  analysis/index.html   (if present)
docs/
  PACK_README.md
  MODEL_CARD.md
```

### Build
```bash
reasonlite pack ./runs/exp_reasonlite_demo
# => writes ./runs/exp_reasonlite_demo/pack/reasonlite_pack.zip
```

### Import
```bash
reasonlite unpack ./runs/exp_reasonlite_demo/pack/reasonlite_pack.zip
```
