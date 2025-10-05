
# ReasonLite: Licensing & Chain-of-Thought (CoT) Policy

**Goal:** Do the right thing by default — be explicit about CoT handling and dataset licensing.

## Defaults
- `license_mode: strict`
- `allowed_trace_sources: ["synthetic","human"]` (no third-party trace storage by default)
- Traces **can** be stored/emitted unless you turn them off:
  - `policy_allow_store_traces: true`
  - `policy_allow_emit_traces: true`
- Exports are faithful (no redaction) unless `policy_redact_in_exports: true`.

## Switches (config keys)
```yaml
# Storage & emission
policy_allow_store_traces: true        # disable to avoid writing traces to disk (cache/debug/pack)
policy_allow_emit_traces: true         # disable to prevent students from emitting rationales
policy_allow_eval_with_traces: true    # disable if evaluation should not rely on traces
policy_redact_in_exports: false        # enable to scrub traces in exported packs

# Licensing
policy_license_mode: strict            # strict|permissive (advisory)
project_license: Apache-2.0
dataset_licenses:
  - "GSM8K: MIT"
  - "HotpotQA: CC BY-SA 4.0"
policy_allowed_trace_sources: "synthetic,human"   # omit "third_party" unless permitted
```

## Operational effects
- If `policy_allow_store_traces = false`:
  - Teacher trace caching is disabled automatically.
  - Debug outputs redact `teacher_trace` and `pred_trace`.
- If `policy_allow_emit_traces = false`:
  - Students return empty traces; training still works with answer-only/consistency modes.
- If `policy_redact_in_exports = true`:
  - `teacher_trace` fields are set to `null` in exported packs.

## CLI
```bash
reasonlite policy show
reasonlite policy default  # reset to shipped defaults
```
