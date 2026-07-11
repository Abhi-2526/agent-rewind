# Design: AWS Bedrock recording (deferred — not yet implemented)

Status: **design only**, agreed 2026-07. Bedrock deliberately does NOT use the
`_Surface` mechanism, because boto3's client methods do not exist as class
attributes to patch.

## Why `_Surface` can't cover boto3

`boto3.client("bedrock-runtime")` builds its Python methods **per instance**
at client-creation time (`botocore.client.ClientCreator` synthesizes
`converse`, `invoke_model`, … from the service JSON). There is no
`BedrockRuntime.converse` class attribute for `_install_surface` to replace.
Every synthesized method, however, funnels through ONE choke point:

```python
botocore.client.BaseClient._make_api_call(self, operation_name, api_params)
```

That is the canonical interception seam (the same one moto-style tools use),
and `_install_patch` (the refcounted, reversible installer) works on it
directly.

## Hook design

- `patch_bedrock()` patches `BaseClient._make_api_call` with a wrapper that:
  - passes through untouched unless
    `self._service_model.service_name == "bedrock-runtime"`
    and `operation_name in {"Converse", "ConverseStream", "InvokeModel",
    "InvokeModelWithResponseStream"}`;
  - records `request = {"operation": operation_name, "params": api_params}`
    under `event_name = f"bedrock.{operation_name}"`, kind `"llm"`;
  - is refcounted/reversible like every other patch, and warns via
    `PatchGapWarning` if `_make_api_call` vanishes.

## Response handling (the non-trivial part)

Bedrock responses are plain dicts — revival is passthrough — with two
exceptions:

1. **`ConverseStream`** returns `{"stream": EventStream}` where
   `botocore.eventstream.EventStream` yields plain dict events. Record: wrap
   the stream in `RecordingStream` (dump = identity) and return
   `{**response, "stream": recording_stream}`. Replay: serve
   `{**recorded, "stream": ReplayStream(chunks, error, step)}` — mid-stream
   errors ride the existing `make_replayed_error` machinery.
2. **`InvokeModel`** returns `{"body": StreamingBody}` (read-once). Record:
   `raw = body.read()` (bounded — LLM payloads, not S3 objects), record
   `raw` as bytes (the existing bytes marker / blob externalization applies),
   and hand the caller a `BytesIO`-backed shim exposing
   `read()/close()/iter_lines()`. Replay: same shim over the recorded bytes.
   `InvokeModelWithResponseStream` combines both patterns
   (`{"body": EventStream}` of dicts carrying base64 `bytes` fields — already
   JSON-able).

Volatile fields: `ResponseMetadata.RequestId`/HTTP headers differ per call but
live in the RESPONSE (not the fingerprint), so strict replay is unaffected;
requests are `api_params` and deterministic. If an agent embeds the request id
into a follow-up prompt, the existing `normalize=` hook is the documented
remedy.

## Testing plan

`botocore.stub.Stubber` composes with the hook: our wrapper sits ABOVE
botocore's event system, so record-mode calls fall through to the Stubber's
canned responses — no network, no credentials (use
`boto3.client(..., region_name="us-east-1", aws_access_key_id="x",
aws_secret_access_key="y")`). Poison-on-replay = a Stubber with no queued
responses (any live call raises). EventStream test fixtures can be built from
`botocore.eventstream.EventStreamMessage` or by stubbing the parsed dict
directly at the `_make_api_call` return level.

## Scope estimate & prerequisites

~200 lines (hook + two shims) + ~250 lines of tests. Requires `boto3` as a
dev-only extra (`bedrock = ["boto3>=1.34"]`) and an sdk-canary line. Nothing
about it blocks or interacts with the `_Surface` providers.

## Explicitly out of scope until then

`bedrock-agent-runtime` (Agents for Bedrock), S3-scale `InvokeModel` bodies,
and SigV4-level replay fidelity (rewind replays parsed responses, not wire
bytes).
