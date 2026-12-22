# Find the contract you need

**Reader question:** I know what I want to do. Where should I look up parameters, limits, and versions?

**Prerequisites:** None; new users should start with [Learn](README.md). **Outcome:** Find the authoritative entry point for a question without rereading the entire tutorial sequence.

## Look up a question

| Question | Where to look |
|---|---|
| How do I start, stop, subscribe to, or recover a Run? | Runtime and session operations in the [API contract](api_surface.md) |
| What must Database or RunStore implement? | Storage and extension protocols in the [API contract](api_surface.md) |
| How do realtime multimodal model sessions work? | [Realtime Model Sessions](realtime-models.md) (Python `>= 0.4.0` on PyPI; JS/Rust local source) |
| Why does work continue after disconnection, or why is a run handle missing? | [Diagnose failures and check limits](errors-and-limits.md) |
| What do cursor, Run, and Session mean? | [The glossary](glossary.md) |
| Has a change been released? | [Changelog](CHANGELOG.md) |

Reference supports lookup rather than replacing procedural tutorials. Each Learn page has Code evidence with repository paths and symbol names. For implementation details, check the source for the relevant version.

## Version boundaries

These docs use the authoritative Python `flops-agent` v0.4.0 (published on PyPI) as their baseline alongside `flops_agent_js` v0.3.0 (published on npm, with local v0.4.0 kernel parity updates in source) and `flops_agent_rust` v0.3.0 (available from local source; not yet published on crates.io). A source branch can continue to evolve. Finding a new method on a source branch does not prove that your installed package release contains it. Compare release notes and your installed version before upgrading.

Both the Changelog page and its Markdown export contain released version sections only.

## Entry points for agents

The [documentation index](https://flops-agent.xenotech.studio/docs-index.json) includes each page's title, section, group, canonical_url, markdown_url, and searchable headings. Section is either learn or reference. Group and manifest order describe the learning sequence.

Each page's Raw Markdown link and Copy page Markdown control use the same build-generated text, with section and canonical metadata at the top. Source URLs look like `/docs-source/api_surface.md`; they are not redirects to GitHub. This page is available at `/docs-source/reference.md`.

Changing sections or chapters does not change existing page URLs. Return to [Learn](README.md) for a guided sequence, or go directly to [errors and limits](errors-and-limits.md) when debugging.

## Next steps

Next, read the [API contract](api_surface.md). Move from the reference index to specific interfaces and check the parameters and responsibilities of Runtime operations, events, storage, and extension protocols.

If you want to jump directly to:

- [Learn](README.md) — Follow the guided introduction to the framework.
- [Errors and limits](errors-and-limits.md) — Diagnose failures by symptom.

## Code evidence

- `src/flops_agent/__init__.py`: the public package facade and its boundaries.
- `src/flops_agent/engine/runtime.py` (`Runtime.start`): actual start parameters; the API page locates the remaining entry points individually.
