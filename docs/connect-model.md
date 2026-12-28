# Connect your own model

In [Build your first app](01-quick-start.md), `llm` was your `PseudoLLMStreamClient`, which scripted the model’s replies. This page replaces it with real calls: start with the packaged LLM module, then decide whether your provider’s interface needs your own implementation.

## Start with the packaged LLM module

Keep the setup from 01 (Python `flops-agent[providers]==0.4.0` includes `httpx`; JS `flops_agent_js@0.4.0` uses built-in `fetch`; Rust `flops_agent_rust` `0.4.0` uses `reqwest`). `OpenAIStreamClient` is the packaged streaming Chat Completions LLM module in all three runtimes. When a provider exposes a compatible API, reuse it and change environment variables to switch providers or models.

Inject your provider-issued key into `MODEL_API_KEY` through the runtime environment, not source code. Set the remaining configuration like this, replacing the placeholders before running:

```sh
export MODEL_PROVIDER=openai-compatible
export MODEL_NAME=your-model-name
export MODEL_BASE_URL=https://your-endpoint.example/v1
```

`MODEL_BASE_URL` is the API root; the LLM module appends `/chat/completions`. The placeholder is not a working endpoint. Compatible endpoints must support the request fields and stream format used here; tool support needs separate verification.

First check connectivity. Save and run the snippet for your SDK to verify that a short reply arrives incrementally:

<!-- lang-tabs -->
<details open>
<summary>Python</summary>

Save as `model_check.py` and run `python model_check.py`.

```python
import asyncio
import os
from flops_agent import Error, OpenAIStreamClient, Runtime, TextDelta

async def main():
    llm_module = OpenAIStreamClient(
        api_key=os.environ["MODEL_API_KEY"],
        model=os.environ["MODEL_NAME"],
        base_url=os.environ["MODEL_BASE_URL"],
    )
    async for event in Runtime(llm=llm_module).ask("Reply with one short sentence."):
        if isinstance(event, TextDelta):
            print(event.text, end="", flush=True)
        elif isinstance(event, Error):
            raise RuntimeError(event.message)
    print()

asyncio.run(main())
```

</details>
<details>
<summary>JavaScript / TypeScript</summary>

Save as `model_check.mjs` and run `node model_check.mjs`.

```js
import { Error as ErrorEvent, OpenAIStreamClient, Runtime, TextDelta } from "flops_agent_js";

const llm_module = new OpenAIStreamClient({
  api_key: process.env.MODEL_API_KEY,
  model: process.env.MODEL_NAME,
  base_url: process.env.MODEL_BASE_URL,
});
for await (const event of new Runtime({ llm: llm_module }).ask("Reply with one short sentence.")) {
  if (event instanceof TextDelta) {
    process.stdout.write(event.text);
  } else if (event instanceof ErrorEvent) {
    throw new Error(event.message);
  }
}
console.log();
```

</details>
<details>
<summary>Rust</summary>

```rust
use std::{env, sync::Arc};
use futures::StreamExt;
use flops_agent_rust::{AgentEvent, OpenAIStreamClient, Runtime};

#[tokio::main]
async fn main() {
    let llm_module = OpenAIStreamClient::new(
        env::var("MODEL_API_KEY").expect("MODEL_API_KEY"),
        env::var("MODEL_NAME").expect("MODEL_NAME"),
        Some(env::var("MODEL_BASE_URL").expect("MODEL_BASE_URL")),
        None,
    ).unwrap();
    let runtime = Runtime::builder().llm(Arc::new(llm_module)).build();
    let mut events = runtime.ask("Reply with one short sentence.", None).await.unwrap();
    while let Some(event) = events.next().await {
        match event {
            AgentEvent::TextDelta(delta) => print!("{}", delta.text),
            AgentEvent::Error(err) => panic!("{}", err.message),
            _ => {}
        }
    }
    println!();
}
```

</details>
<!-- /lang-tabs -->

`Runtime.ask()` yields runtime events directly: `TextDelta.text` contains incremental text, and `Error.message` (`AgentEvent::Error(err)` in Rust) contains an error message. Missing environment variables fail fast; check your service configuration for authentication, model-name, or endpoint errors. Once connected, organize the LLM module into a reusable application module.

## Implement your own LLM module

Use the LLM seam when the provider has an incompatible API, requires a proprietary SDK, or needs your own retry, fallback, or per-request routing policy. The `PseudoLLMStreamClient` from 01 already fits this call shape. Replace its inner scripted stream with a real request and data conversion to create your own LLM module; subclassing the packaged implementation is unnecessary.

The `LLMStreamClient` method signature is:

<!-- lang-tabs -->
<details open>
<summary>Python</summary>

```python
async def acompletion(self, **completion_kwargs: object) -> AsyncIterator[StreamChunk]:
    ...
```

</details>
<details>
<summary>JavaScript / TypeScript</summary>

```ts
interface LLMStreamClient {
  acompletion(request: Record<string, unknown>): Promise<AsyncIterable<StreamChunk>>;
}
```

</details>
<details>
<summary>Rust</summary>

```rust
#[async_trait]
pub trait LLMStreamClient: Send + Sync {
    async fn acompletion(&self, request: Map<String, Value>) -> Result<ChunkStream, LlmError>;
}
```

</details>
<!-- /lang-tabs -->

The framework first awaits `llm_module.acompletion(...)`, then asynchronously iterates the returned stream. Yield `StreamChunk` values such as `TextStreamChunk` or `ToolCallStreamChunk`; the runtime later converts them into events such as `TextDelta`. Do not return a complete string, raw network bytes, or runtime events.

Save this adaptable LLM module that calls a model over HTTP. To show where conversion happens, it uses an **illustrative endpoint contract**: send JSON containing fields such as `messages`, `tools`, and `model` to `/generate`; receive newline-delimited JSON (NDJSON), with one text or tool-call fragment per line and end-of-response marking the end of the stream. This is not a universal provider protocol. Adapt the request fields, authentication, and response conversion to your own API, or connect your SDK here.

The two response-line shapes are shown below; tool arguments arrive as string fragments:

```json
{"type":"text","text":"A short reply."}
{"type":"tool_call","index":0,"id":"call-1","name":"get_weather","arguments_delta":"{\"city\":\"Example City\"}"}
```

<!-- lang-tabs -->
<details open>
<summary>Python</summary>

Save as `model_module.py`.

```python
import json
import os
from typing import AsyncIterator

import httpx
from flops_agent import (
    LLMStreamClient, OpenAIStreamClient, StreamChunk,
    TextStreamChunk, ToolCallStreamChunk,
)

class CustomLLMStreamClient:
    def __init__(self, *, api_key: str, model: str, base_url: str):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")

    async def acompletion(self, **completion_kwargs: object) -> AsyncIterator[StreamChunk]:
        request = dict(completion_kwargs)
        request.setdefault("model", self.model)

        async def stream() -> AsyncIterator[StreamChunk]:
            headers = {"Authorization": f"Bearer {self.api_key}"}
            async with httpx.AsyncClient(timeout=120.0) as client:
                async with client.stream(
                    "POST", f"{self.base_url}/generate",
                    headers=headers, json=request,
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.strip():
                            continue
                        item = json.loads(line)
                        if item["type"] == "text":
                            yield TextStreamChunk(text=item["text"])
                        elif item["type"] == "tool_call":
                            yield ToolCallStreamChunk(
                                index=item["index"], id=item.get("id"),
                                name=item.get("name"),
                                arguments_delta=item.get("arguments_delta"),
                            )
                        else:
                            raise ValueError("Unsupported stream item type")
        return stream()
```

</details>
<details>
<summary>JavaScript / TypeScript</summary>

Save as `model_module.mjs`.

```js
import { OpenAIStreamClient, TextStreamChunk, ToolCallStreamChunk } from "flops_agent_js";

export class CustomLLMStreamClient {
  constructor({ api_key, model, base_url }) {
    this.api_key = api_key;
    this.model = model;
    this.base_url = base_url.replace(/\/+$/, "");
  }

  async acompletion(completion_kwargs) {
    const request = { model: this.model, ...completion_kwargs };
    const { api_key, base_url } = this;

    async function* stream() {
      const response = await fetch(`${base_url}/generate`, {
        method: "POST",
        headers: { "Authorization": `Bearer ${api_key}`, "Content-Type": "application/json" },
        body: JSON.stringify(request),
      });
      if (!response.ok || !response.body) {
        throw new Error(`HTTP ${response.status}`);
      }
      const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
      let buffer = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += value;
        const lines = buffer.split("\n");
        buffer = lines.pop() ?? "";
        for (const line of lines) {
          if (!line.trim()) continue;
          const item = JSON.parse(line);
          if (item.type === "text") {
            yield new TextStreamChunk({ text: item.text });
          } else if (item.type === "tool_call") {
            yield new ToolCallStreamChunk({
              index: item.index, id: item.id, name: item.name,
              arguments_delta: item.arguments_delta,
            });
          } else {
            throw new Error("Unsupported stream item type");
          }
        }
      }
    }
    return stream();
  }
}
```

</details>
<details>
<summary>Rust</summary>

Add `reqwest = { version = "0.12", features = ["json", "stream"] }`, `tokio = { version = "1", features = ["rt-multi-thread", "macros", "sync"] }`, and `tokio-stream = "0.1"` to `Cargo.toml` alongside `flops_agent_rust`, `futures`, `async-trait`, and `serde_json`.

```rust
use std::sync::Arc;
use async_trait::async_trait;
use futures::StreamExt;
use serde_json::{Map, Value};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use flops_agent_rust::{
    ChunkStream, LLMStreamClient, LlmError, OpenAIStreamClient, StreamChunk,
    TextStreamChunk, ToolCallStreamChunk,
};

pub struct CustomLLMStreamClient {
    api_key: String,
    model: String,
    base_url: String,
    client: reqwest::Client,
}

impl CustomLLMStreamClient {
    pub fn new(api_key: String, model: String, base_url: String) -> Self {
        Self {
            api_key,
            model,
            base_url: base_url.trim_end_matches('/').to_string(),
            client: reqwest::Client::new(),
        }
    }
}

#[async_trait]
impl LLMStreamClient for CustomLLMStreamClient {
    async fn acompletion(&self, mut request: Map<String, Value>) -> Result<ChunkStream, LlmError> {
        request.entry("model".to_string()).or_insert_with(|| Value::String(self.model.clone()));
        let resp = self.client
            .post(format!("{}/generate", self.base_url))
            .bearer_auth(&self.api_key)
            .json(&request)
            .send().await
            .map_err(|e| LlmError::Transport { exc_type: "APIConnectionError".into(), message: e.to_string() })?;
        if !resp.status().is_success() {
            return Err(LlmError::Http {
                status_code: resp.status().as_u16(),
                exc_type: "HTTPStatusError".into(),
                message: "HTTP error".into(),
            });
        }
        let (tx, rx) = mpsc::channel(32);
        let mut bytes = resp.bytes_stream();
        tokio::spawn(async move {
            let mut buf = String::new();
            while let Some(Ok(chunk)) = bytes.next().await {
                buf.push_str(&String::from_utf8_lossy(&chunk));
                while let Some(pos) = buf.find('\n') {
                    let line = buf[..pos].trim().to_string();
                    buf.drain(..=pos);
                    if line.is_empty() { continue; }
                    let Ok(item) = serde_json::from_str::<Value>(&line) else {
                        let _ = tx.send(Err(LlmError::Other("Invalid NDJSON".into()))).await;
                        return;
                    };
                    let parsed = match item.get("type").and_then(Value::as_str) {
                        Some("text") => Ok(StreamChunk::Text(TextStreamChunk {
                            text: item["text"].as_str().unwrap_or("").into(),
                        })),
                        Some("tool_call") => Ok(StreamChunk::ToolCall(ToolCallStreamChunk {
                            index: item["index"].as_u64().unwrap_or(0) as usize,
                            id: item.get("id").and_then(Value::as_str).map(Into::into),
                            name: item.get("name").and_then(Value::as_str).map(Into::into),
                            arguments_delta: item.get("arguments_delta").and_then(Value::as_str).map(Into::into),
                        })),
                        _ => Err(LlmError::Other("Unsupported stream item type".into())),
                    };
                    if tx.send(parsed).await.is_err() { return; }
                }
            }
        });
        Ok(Box::pin(ReceiverStream::new(rx)))
    }
}
```

</details>
<!-- /lang-tabs -->

This minimal implementation preserves a request-level `model`, using the constructor’s model only when it is absent. Tool-call `index`, `id`, `name`, and `arguments_delta` must correspond to incremental data for the same call; do not turn tool calls into ordinary text. Network, HTTP status, and parsing failures propagate, and cancellation is not swallowed.

## Make providers and models switchable

A factory selects the LLM module's **implementation class** from the environment at startup. Append the factory below to your model module: without `MODEL_PROVIDER`, it selects the packaged implementation; `custom` selects your implementation. The URL, key, and default model here are stable deployment configuration. Never write a user's configuration back to these attributes while handling a request. The resulting instance must safely serve concurrent requests.

<!-- lang-tabs -->
<details open>
<summary>Python</summary>

```python
def build_llm_module() -> LLMStreamClient:
    settings = dict(
        api_key=os.environ["MODEL_API_KEY"],
        model=os.environ["MODEL_NAME"],
        base_url=os.environ["MODEL_BASE_URL"],
    )
    provider = os.environ.get("MODEL_PROVIDER", "openai-compatible")
    if provider == "custom":
        return CustomLLMStreamClient(**settings)
    if provider == "openai-compatible":
        return OpenAIStreamClient(**settings)
    raise ValueError("Unsupported MODEL_PROVIDER")
```

</details>
<details>
<summary>JavaScript / TypeScript</summary>

```js
export function build_llm_module() {
  const settings = {
    api_key: process.env.MODEL_API_KEY,
    model: process.env.MODEL_NAME,
    base_url: process.env.MODEL_BASE_URL,
  };
  const provider = process.env.MODEL_PROVIDER ?? "openai-compatible";
  if (provider === "custom") return new CustomLLMStreamClient(settings);
  if (provider === "openai-compatible") return new OpenAIStreamClient(settings);
  throw new Error("Unsupported MODEL_PROVIDER");
}
```

</details>
<details>
<summary>Rust</summary>

```rust
pub fn build_llm_module() -> Arc<dyn LLMStreamClient> {
    let api_key = std::env::var("MODEL_API_KEY").expect("MODEL_API_KEY");
    let model = std::env::var("MODEL_NAME").expect("MODEL_NAME");
    let base_url = std::env::var("MODEL_BASE_URL").expect("MODEL_BASE_URL");
    let provider = std::env::var("MODEL_PROVIDER").unwrap_or_else(|_| "openai-compatible".into());
    match provider.as_str() {
        "custom" => Arc::new(CustomLLMStreamClient::new(api_key, model, base_url)),
        "openai-compatible" => Arc::new(
            OpenAIStreamClient::new(api_key, model, Some(base_url), None).unwrap()
        ),
        _ => panic!("Unsupported MODEL_PROVIDER"),
    }
}
```

</details>
<!-- /lang-tabs -->

The factory determines which implementation to construct at startup; routing determines the destination of each call. The next section shows how one LLM module supports dynamic provider switching. Each request carries its model and credentials; the constructor-configured examples above need their authentication adapters to accept those per-request credentials.

## An LLM module with dynamic provider switching

**Dynamic switching** lets one LLM module use different providers and models for different requests, including changing the destination for subsequent calls during a run. This requires two things: **the module retains no per-request state**, and **each call receives its model and credentials** through `acompletion(...)`. Switching during a run means selecting a new destination when building the next request; it does not reroute a request already sent or a stream already in progress.

These requirements also ensure concurrency safety. The framework supports concurrent conversations, multiple agents, and multiple users by design. The application constructs Runtime once and shares it across sessions; each Run has its own Runner, and runs call the same LLM module injected as `llm` concurrently. Never store a request's user, model, or key on `self`; use them only in that call's local variables. A router may hold stable configuration and reusable underlying LLM modules. “No per-request state” means it does not remember which user's request is current, and the same requirement applies to the underlying modules.

The following `RouterClient` demonstrates switching destinations per request: it uses the prefix of `model` to select one of two simulated LLM modules, then forwards the remaining model name and current credentials. The prefix is an application convention, not a routing feature built into the framework. The example uses two concurrent runs to verify that different destinations share one module. To switch destinations on a later call within one run, the application supplies a new model and credentials when building that next request. The keys below are fake test values.

<!-- lang-tabs -->
<details open>
<summary>Python</summary>

Save as `request_routing.py` and run `python request_routing.py`.

```python
import asyncio
from collections.abc import AsyncIterator
from flops_agent import (
    Error, LLMStreamClient, Query, Runner, Runtime, Session,
    StreamChunk, TextDelta, TextStreamChunk,
)

class DemoClient:
    def __init__(self, label: str):
        self.label = label

    async def acompletion(self, **kw: object) -> AsyncIterator[StreamChunk]:
        model, api_key = kw["model"], kw["api_key"]

        async def stream() -> AsyncIterator[StreamChunk]:
            await asyncio.sleep(0)
            assert api_key == f"demo-only-{self.label}"
            yield TextStreamChunk(text=f"{self.label}: {model}")

        return stream()

class RouterClient:
    def __init__(self):
        self.modules = {"fast": DemoClient("A"), "careful": DemoClient("B")}

    async def acompletion(self, **kw: object) -> AsyncIterator[StreamChunk]:
        route, separator, model = str(kw["model"]).partition("/")
        if not separator or not model or route not in self.modules:
            raise ValueError("Unknown model route")
        request = dict(kw)
        request["model"] = model
        return await self.modules[route].acompletion(**request)

class RoutedRunner(Runner):
    async def build_request(self):
        request = await super().build_request()
        request.update(model=self.context["model"], api_key=self.context["api_key"])
        return request

async def main():
    llm_module = RouterClient()
    assert isinstance(llm_module, LLMStreamClient)
    runtime = Runtime(llm=llm_module, runner=RoutedRunner)

    async def reply(session_id, model, api_key):
        run = runtime.start(
            Session(session_id), Query.text("Hello"),
            context={"model": model, "api_key": api_key},
        )
        parts = []
        async for delivery in run:
            event = delivery.event
            if isinstance(event, Error):
                raise RuntimeError(event.message)
            if isinstance(event, TextDelta):
                parts.append(event.text)
        return "".join(parts)

    results = await asyncio.gather(
        reply("one", "fast/small", "demo-only-A"),
        reply("two", "careful/large", "demo-only-B"),
    )
    assert results == ["A: small", "B: large"]
    print(*results, sep="\n")

asyncio.run(main())
```

</details>
<details>
<summary>JavaScript / TypeScript</summary>

Save as `request_routing.mjs` and run `node request_routing.mjs`.

```js
import {
  Error as ErrorEvent, Query, Runner, Runtime, Session,
  TextDelta, TextStreamChunk,
} from "flops_agent_js";

class DemoClient {
  constructor(label) { this.label = label; }
  async acompletion(kw) {
    const { model, api_key } = kw;
    const label = this.label;
    async function* stream() {
      await Promise.resolve();
      if (api_key !== `demo-only-${label}`) throw new Error("Key mismatch");
      yield new TextStreamChunk({ text: `${label}: ${model}` });
    }
    return stream();
  }
}

class RouterClient {
  modules = { fast: new DemoClient("A"), careful: new DemoClient("B") };
  async acompletion(kw) {
    const raw = String(kw.model ?? "");
    const slash = raw.indexOf("/");
    const route = raw.slice(0, slash), model = raw.slice(slash + 1);
    if (slash <= 0 || !model || !this.modules[route]) throw new Error("Unknown model route");
    return await this.modules[route].acompletion({ ...kw, model });
  }
}

class RoutedRunner extends Runner {
  async build_request() {
    const request = await super.build_request();
    return { ...request, model: this.context.model, api_key: this.context.api_key };
  }
}

const runtime = new Runtime({ llm: new RouterClient(), runner: RoutedRunner });
async function reply(session_id, model, api_key) {
  const run = runtime.start(new Session(session_id), Query.text("Hello"), {
    context: { model, api_key },
  });
  const parts = [];
  for await (const delivery of run) {
    if (delivery.event instanceof ErrorEvent) throw new Error(delivery.event.message);
    if (delivery.event instanceof TextDelta) parts.push(delivery.event.text);
  }
  return parts.join("");
}

const results = await Promise.all([
  reply("one", "fast/small", "demo-only-A"),
  reply("two", "careful/large", "demo-only-B"),
]);
console.log(results.join("\n"));
```

</details>
<details>
<summary>Rust</summary>

Rust injects request-level overrides via `RunnerHooks::modify_request` instead of subclassing `Runner`.

```rust
use std::{collections::HashMap, sync::Arc};
use async_trait::async_trait;
use futures::{stream, StreamExt};
use serde_json::{json, Map, Value};
use flops_agent_rust::{
    AgentEvent, ChunkStream, LLMStreamClient, LlmError, Query,
    RunnerHooks, Runtime, Session, StreamChunk, TextStreamChunk,
};

struct DemoClient(&'static str);

#[async_trait]
impl LLMStreamClient for DemoClient {
    async fn acompletion(&self, kw: Map<String, Value>) -> Result<ChunkStream, LlmError> {
        let model = kw["model"].as_str().unwrap_or("").to_string();
        let api_key = kw["api_key"].as_str().unwrap_or("");
        assert_eq!(api_key, format!("demo-only-{}", self.0));
        let label = self.0;
        Ok(Box::pin(stream::iter(vec![Ok(StreamChunk::Text(TextStreamChunk {
            text: format!("{label}: {model}"),
        }))])))
    }
}

struct RouterClient(HashMap<&'static str, Arc<DemoClient>>);

#[async_trait]
impl LLMStreamClient for RouterClient {
    async fn acompletion(&self, mut kw: Map<String, Value>) -> Result<ChunkStream, LlmError> {
        let raw = kw.get("model").and_then(Value::as_str).unwrap_or("").to_string();
        let (route, model) = raw.split_once('/').ok_or_else(|| LlmError::Other("Unknown model route".into()))?;
        let target = self.0.get(route).ok_or_else(|| LlmError::Other("Unknown model route".into()))?;
        kw.insert("model".into(), Value::String(model.to_string()));
        target.acompletion(kw).await
    }
}

struct RoutedHooks;

#[async_trait]
impl RunnerHooks for RoutedHooks {
    async fn modify_request(&self, request: &mut Map<String, Value>, _s: &Session, context: Option<&Value>) {
        if let Some(ctx) = context.and_then(Value::as_object) {
            if let Some(m) = ctx.get("model") { request.insert("model".into(), m.clone()); }
            if let Some(k) = ctx.get("api_key") { request.insert("api_key".into(), k.clone()); }
        }
    }
}

#[tokio::main]
async fn main() {
    let mut modules = HashMap::new();
    modules.insert("fast", Arc::new(DemoClient("A")));
    modules.insert("careful", Arc::new(DemoClient("B")));
    let runtime = Runtime::builder()
        .llm(Arc::new(RouterClient(modules)))
        .runner_hooks_factory(Arc::new(|| Box::new(RoutedHooks)))
        .build();

    let reply = |sid: &'static str, model: &'static str, key: &'static str| {
        let rt = runtime.clone();
        async move {
            let run = rt.start(Session::new(sid), Some(Query::text("Hello")), None, None,
                Some(json!({"model": model, "api_key": key}))).unwrap();
            let mut sub = run.subscribe(0).await;
            let mut out = String::new();
            while let Some(d) = sub.next().await {
                match d.event {
                    AgentEvent::Error(e) => panic!("{}", e.message),
                    AgentEvent::TextDelta(t) => out.push_str(&t.text),
                    _ => {}
                }
            }
            out
        }
    };
    let (a, b) = tokio::join!(
        reply("one", "fast/small", "demo-only-A"),
        reply("two", "careful/large", "demo-only-B"),
    );
    println!("{a}\n{b}");
}
```

</details>
<!-- /lang-tabs -->

```text
A: small
B: large
```

`RoutedRunner` (or `RoutedHooks` in Rust) bridges each run's `context` into completion parameters; `Runtime.start()` accepts that context, whereas `Runtime.ask()` has no per-request model argument. Each simulated LLM module checks its own request's fake key after yielding control, verifying that these two concurrent calls do not mix credentials. In a real application, the trusted application layer selects an allowed model and obtains its credentials; the underlying adapter uses them for authentication rather than placing them in messages or logs.

If request A writes user A's key to a shared instance's `self.api_key`, request B can overwrite it with user B's key while A is waiting. A may then resume and call the provider as B. This is why an LLM module must not retain the current request's state: the factory constructs the instance, and differences between calls belong in request parameters.

## Connect it to your app

Put your model module beside the app from 01 and replace `build_runtime()` with the following. Call this assembly function once at application startup and reuse the returned Runtime and LLM module, rather than reconstructing them for each request. This code keeps deployment defaults; models and credentials that vary by run enter through the Runner request-building path above. Keep the other imports, `get_weather`, and entry point from 01:

<!-- lang-tabs -->
<details open>
<summary>Python</summary>

```python
import os
from model_module import build_llm_module

def build_runtime():
    return Runtime(
        agent=Agent(),
        llm=build_llm_module(), tools=[get_weather],
        database=InMemoryDatabase(), run_store=InMemoryRunStore(),
        executor=DefaultToolExecutor(), runner=Runner,
        model=os.environ["MODEL_NAME"],
    )
```

</details>
<details>
<summary>JavaScript / TypeScript</summary>

```js
import { build_llm_module } from "./model_module.mjs";

function build_runtime() {
  return new Runtime({
    agent: new Agent(),
    llm: build_llm_module(), tools: [get_weather],
    database: new InMemoryDatabase(), run_store: new InMemoryRunStore(),
    executor: new DefaultToolExecutor(), runner: Runner,
    model: process.env.MODEL_NAME,
  });
}
```

</details>
<details>
<summary>Rust</summary>

```rust
use std::sync::Arc;
use flops_agent_rust::{
    Agent, DefaultToolExecutor, InMemoryDatabase, InMemoryRunStore, Runtime, ToolRegistry,
};

fn build_runtime(registry: Arc<ToolRegistry>) -> Arc<Runtime> {
    Runtime::builder()
        .agent(Agent::default())
        .llm(build_llm_module())
        .registry(registry)
        .database(Arc::new(InMemoryDatabase::new()))
        .run_store(Arc::new(InMemoryRunStore::new()))
        .executor(Arc::new(DefaultToolExecutor::new(None)))
        .model(std::env::var("MODEL_NAME").expect("MODEL_NAME"))
        .build()
}
```

</details>
<!-- /lang-tabs -->

This replaces both `llm=PseudoLLMStreamClient()` and `model="scripted-model"`. Runtime’s request-level model overrides the LLM module’s default, so the old placeholder must not remain. The original `PseudoLLMStreamClient` class is now unused and can be removed.

Run your app to check that the selected model requests the tool and uses its result in the answer. A real model need not reproduce the scripted output, and a successful text-only request does not establish tool-call compatibility. In your product, construct and reuse Runtime at startup and keep the `load_session()`, `start()`, and subscription path.

## Boundaries

Your product supplies credentials and configuration; the framework does not manage keys or discover credentials. Do not put keys in source code. The example URL is a placeholder: real calls require your own key and a working endpoint. Without a real key, you can verify construction, protocol adaptation, and local simulated calls, but cannot claim that a real provider has been verified.

The example LLM modules do not automatically retry or fall back. Provider retry, fallback, and routing policies belong to the product. All three runtimes separately offer optional `Runtime.llm_stream_retry` (`LLMStreamRetryPolicy`) to resend the current step when a stream call fails; it is disabled by default. It provides no cross-provider fallback and does not replace provider-specific LLM module policy. Avoid duplicated retries across layers; retries after output has begun also need to handle duplicate content.

The factory selects an implementation, and the router selects a destination per request. Both are application-defined; the framework has no built-in multi-provider router, but shared LLM modules must meet the concurrency requirement of retaining no per-request state. The custom interface illustrates only text and tool calls. Adapt reasoning, finish reasons, or usage fields to the provider’s actual responses as needed. Tool execution and authorization remain product responsibilities.

## Next steps

Next, read [Scheduling work with Session and Run](03-streaming-and-sse.md). Use the Runtime your product keeps around to start work, leave it running, and return for its results.

If you want to jump directly to:

- [Errors and limits](errors-and-limits.md) — Diagnose configuration and runtime failures.

## Code evidence

These paths refer to the authoritative Python `flops-agent` v0.4.0 package (with 1:1 counterparts in `flops_agent_js/src/flops_agent/` and `flops_agent_rust/src/`):

- `flops_agent/seams/llm_client.py`: runtime-checkable `LLMStreamClient` protocol and method signature.
- `flops_agent/providers/openai.py`: constructor arguments, request-level model override, and streaming request conversion.
- `flops_agent/entities/contracts.py`: text and tool-call chunk fields.
- `flops_agent/entities/events.py`: `TextDelta` and `Error` (`ErrorEvent` in Rust) runtime events.
- `flops_agent/engine/runtime.py`: LLM module and model injection, optional retry configuration, and `ask()` event output.
- `flops_agent/engine/runner.py`: optional retry execution and cancellation propagation.
- `flops_agent/engine/runtime.py`, `flops_agent/engine/runner.py`: per-run context and completion request construction for the routing example.
