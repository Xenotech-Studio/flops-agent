# What is flops-agent

flops-agent is a server-side agent framework (Python authoritative reference v0.4.0, plus native JavaScript / TypeScript and Rust implementations) for embedding an agent runtime in your backend service. It provides the core loop of model calls, tool execution, and result feedback, along with sessions, run state, and streaming output. Connect your LLM module and business tools, start with the default loop, and add product logic through Runner, Memory, and executor interfaces.

## Why use it

- **Start with an established loop.** Reuse model calls, tool dispatch, and result feedback so you can focus on business tools and product interfaces.
- **Extend product behavior as needed.** Use Runner hooks to adjust model input, checks before tool execution, and interactions within the existing loop.
- **Build a service.** Runs are independent of client subscriptions, so you can embed the agent in a backend and stream results to clients.
- **Reach your business resources.** Tools can run on the server or access user devices and shared resources through remote executors you integrate.

## What it does

- **Call business tools.** Supply functions or tool definitions with handlers to Runtime; execution results enter the session for the next model call.
- **Connect memory and session storage.** Agent reads and updates memory through Memory, while Session uses Database for persistence; you provide memory retrieval logic and persistent backends.
- **Stream output and reconnect.** Runs retain events and server cursors so clients can reconnect and replay output through your product's subscription endpoint.
- **Stop, wait, and recover.** The framework supports stop requests, waiting for user input, and restart recovery when you supply persistent storage and recovery callbacks.

## Start here

Run the offline example in [Run a task in five minutes](01-quick-start.md) to observe tool calls and memory output without an API key. Then read [How a user question is answered](02-core-concepts.md) to learn how Runtime, Session, Query, and runs fit together before connecting a business tool of your own. For interface details, go to [Reference](reference.md).

## Boundaries

The framework is in public beta across three language runtimes: Python `flops-agent` v0.4.0 is published on PyPI, JavaScript / TypeScript `flops_agent_js` v0.3.0 is published on npm (with local v0.4.0 kernel parity updates in source), and Rust `flops_agent_rust` v0.3.0 is available from local source (not yet published on crates.io). The offline example demonstrates the loop; a real integration still needs an LLM module, HTTP endpoints, persistent backends, and authorization logic. Validate tool arguments, idempotency, and recovery paths. Recovery after a process restart requires persisted sessions and run records, plus product code to reconstruct the execution context; the default in-memory stores cannot provide it.

To centralize enterprise data or let a cloud-hosted agent call tools on employee computers and shared devices, integrate the storage interfaces and remote execution protocol. The framework provides cryptographic primitives, but your product determines storage location, key management, device connections, and access permissions. Employee privacy protections require separate product design and validation.

## Continue reading

Next, read [Build your first app](01-quick-start.md). Run the offline example to connect the framework’s capabilities to working code for a model-and-tool interaction.

If you want to jump directly to:

- [Connect your own model](connect-model.md) — Replace the example’s LLM module and model configuration.
- [Scheduling work with Session and Run](03-streaming-and-sse.md) — Start work, step away, and return for results.
- [Stop a task and accept user input](05-cancellation-and-suspension.md) — Handle stopping, suspension, and additional input.
- [Save and continue conversations](04-sessions-and-persistence.md) — Persist conversations and run records.
- [Recover tasks after a restart](06-recovery.md) — Complete recovery prerequisites and validation.
- [Control model input in long conversations](context-window.md) — Configure history projection and summaries.
- [Add tools to an agent](07-extending.md) — Register business functions and verify their results.
- [Implement product policy at the right extension point](customize-runner.md) — Choose policy hooks such as tool gates.
- [Realtime Model Sessions](realtime-models.md) — Bidirectional realtime multimodal models (Python `>= 0.4.0` only; not yet in JS/TS or Rust).
- [Integrate the example into a product](08-worked-example.md) — Complete the request path and check the integration.

### Details: responsibilities

| What you need | What the framework provides | What you supply |
|---|---|---|
| Complete a model-and-tool interaction | Runtime, Runner, and tool dispatch | An LLM module and tool business logic |
| Deliver results incrementally to a browser | Events, subscriptions, SSE encoding, and replay cursors | HTTP routes, authentication, and client rendering |
| Continue a conversation on the next request | Session and the Database protocol | A persistent backend and user isolation policy |
| Connect long-term memory | Memory interfaces and call timing | Retrieval logic and memory storage |
| Call tools on remote devices | Executor routing and a message protocol | Device connections, tool implementations, and access authorization |
| Stop, wait for an answer, or recover after restart | Run state, interactions, and recovery orchestration | Product entry points, recovery context, and tool idempotency |

## Sources

All paths below are relative to the flops-agent source repository.

- `src/flops_agent/__init__.py`, `pyproject.toml`: the service-style agent kernel and Python version requirement (with 1:1 TypeScript and Rust ports in `flops_agent_js` and `flops_agent_rust`).
- `src/flops_agent/engine/runner.py` (`Runner.run`, `Runner.run_step`, `Runner._handle_tool_call`): the agent loop, model calls, tool execution, and result feedback.
- `src/flops_agent/engine/runtime.py` (`Runtime`), `src/flops_agent/tools/registry.py` (`ToolRegistry`): model, tool, and executor integration.
- `src/flops_agent/engine/runner.py` (`Runner.project_messages`, `Runner.before_tool`): model-input projection and policy hooks before tool execution.
- `src/flops_agent/entities/agent.py` (`Memory`, `Agent.recall`, `Agent.remember`): the Memory protocol, recall, and post-turn updates; the product implements storage and retrieval.
- `src/flops_agent/seams/database.py` (`Database`): product-supplied session persistence, including storage and encryption choices.
- `src/flops_agent/engine/runtime.py` (`Runtime.start`, `Runtime.sse_stream`): execution independent of subscriptions, SSE, and replay cursors.
- `src/flops_agent/engine/execution.py` (`Run.stop`), `src/flops_agent/engine/runner.py` (`Runner._suspend_for`), `src/flops_agent/engine/runtime.py` (`Runtime.recover`): stop requests, suspension, and recovery orchestration.
- `docs/06-recovery.md`: persistent storage, recovery context, crash handling, and tool idempotency requirements.
- `src/flops_agent/tools/dispatch.py` (`dispatch_tool`), `src/flops_agent/tools/registry.py` (`ToolRouter`), `src/flops_agent/executor/link.py` (`ExecutorLink`): server and remote executor routing, product-owned device connections, and the result delivery protocol.
- `src/flops_agent/tools/on_executor.py` (`BASIC_TOOLS`, `register_on_executor_package`): executor file and command tool names and parameter contracts; the executor must implement the handlers.
- `src/flops_agent/crypto/__init__.py`: cryptographic primitives and product-owned key, identity, and authorization boundaries.
- `docs/01-quick-start.md`, `docs/sample_product/server.py`: the offline example needs no API key and is not a complete HTTP service.
- `pyproject.toml`, `src/flops_agent/__init__.py`, `docs/CHANGELOG.md`: Beta status and the v0.4.0 Python baseline (with npm `flops_agent_js` 0.3.0 and Rust `flops_agent_rust` 0.3.0 source).
