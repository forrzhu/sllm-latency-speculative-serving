# Client-side API facts at the pin (vLLM v0.32.0, commit 5df63a7203cdb9328d824a27b682e77c7b9928be)

Prepared 2026-11-17 on a Mac with no GPU. Purpose: fix what the measurement client (`pilot_client/`) and the mock (`tools/mock_server.py`) may assume about the server.

## Status legend (kept distinct throughout)

- **[SRC]** verified in pinned source: read in the checkout at the commit above. Citations are source-relative `path:line`. This is a statement about code, not about runtime behaviour.
- **[MOCK]** tested locally against the mock: exercised by `tests/` against `tools/mock_server.py`. The mock was written from the [SRC] citations; it proves the client handles that shape, not that the real server emits it.
- **[GPU]** untested until GPU: nothing in this folder has run against a real vLLM server, a real tokenizer, a real proxy or a GPU.

Every row below is [SRC] unless marked otherwise. Nothing here is [GPU]-verified.

Abbreviations for paths:

- `C/` = `vllm/entrypoints/openai/completion/`
- `CH/` = `vllm/entrypoints/openai/chat_completion/`
- `G/` = `vllm/entrypoints/generate/base/`
- `SV/` = `vllm/entrypoints/serve/`
- `B/` = `vllm/benchmarks/`
- `PX` = `examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py`

---

## 1. Endpoints and transport

| Fact | Citation |
|---|---|
| `POST /v1/completions`; streaming answer is a `StreamingResponse` with `media_type="text/event-stream"` | `C/api_router.py:35-37`, `C/api_router.py:69-72` |
| `POST /v1/chat/completions`; same media type | `CH/api_router.py:41-43`, `CH/api_router.py:77-80` |
| Request `Content-Type` must be `application/json`, otherwise a validation error | `SV/utils/api_utils.py:350-356` |
| Request models allow unknown extra fields (they are ignored, logged at DEBUG) | `SV/engine/protocol.py:37-39`, `SV/engine/protocol.py:61-75` |
| Pre-stream failures are returned as a JSON body `{"error": {...}}` with HTTP status `error.code` | `C/api_router.py:57-60`, `CH/api_router.py:64-67` |
| Error object fields: `message`, `type`, `param`, `code` (int) | `SV/engine/protocol.py:79-87` |
| Optional SSE keep-alive comment line `": keep-alive\n\n"`, emitted when the stream is idle for `--sse-keep-alive-interval` seconds; default 0 = disabled | `SV/utils/sse_keep_alive.py:18`, `SV/utils/sse_keep_alive.py:31-33`, `vllm/entrypoints/launchers/cli_args.py:156-162`, `vllm/entrypoints/launchers/cli_args.py:529-533` |
| When `generate()` is cancelled or its generator is closed, the engine request is aborted; the source comment names client disconnect as the cause. `"Request %s aborted."` is logged only when request logging is on | `vllm/v1/engine/async_llm.py:776-784` |

Consequence for the client: comment lines starting with `:` must be skipped and must never be timestamped as content. **[MOCK]** tested (`test_e2e.py::test_keep_alive_comments_are_not_content`).

### Through the native Mooncake proxy (M2/M4) the client-visible contract changes

| Fact | Citation |
|---|---|
| The proxy exposes only `POST /v1/completions` and `POST /v1/chat/completions` | `PX:356-363` |
| No `/tokenize`, `/detokenize`, `/metrics`, `/health`, `/v1/models` route is defined on the proxy | `PX:133`, `PX:356-363` (only two routes in the file) |
| The proxy relays the decoder's bytes with `media_type="application/json"`, not `text/event-stream` | `PX:343` |
| The proxy generates its own `request_id = str(uuid.uuid4())` and sends it as `X-Request-Id` to both workers; the client's `X-Request-Id` header is not forwarded | `PX:317`, `PX:266-270`, `PX:290-293` |
| Transfer id is `xfer-<proxy uuid>` | `PX:258`, `PX:300` |
| The prefill leg is the client body with `stream=False`, `max_tokens=1`, `max_completion_tokens=1` when present, `stream_options` removed; sent as a background task whose response is discarded | `PX:254-278`, `PX:323-327` |
| Decode leg: the client's JSON body with only `kv_transfer_params` added (the prefill leg works on a copy), so `stream`, `stream_options`, `return_token_ids` and the sampling fields reach the decode worker as sent | `PX:316`, `PX:254`, `PX:295-301`, `PX:332-341` |
| The decode worker's response bytes are relayed unmodified, so its usage chunk and any `metrics` object reach the client | `PX:303-308` |
| `raise_for_status()` on the decode leg is called inside the streaming generator, i.e. after the proxy's own 200 has started | `PX:303-306`, `PX:343` |
| Returns HTTP 503 until prefiller discovery finishes | `PX:312-313` |

Consequences (static reading, **[GPU]** for behaviour):

1. `/tokenize` and `/metrics` must be sent to a worker port, not to the proxy. `pilot_client workload --tokenize-url` and `pilot_client scrape --url` are therefore separate from the generation `--base-url`.
2. The client must not require `Content-Type: text/event-stream`. The client parses SSE regardless of content type. **[MOCK]** tested (`test_e2e.py::test_proxy_style_content_type_is_accepted`).
3. The client's request id cannot name the engine request through this proxy. The only join key the client sees is the `id` field of the streamed chunks (`cmpl-<proxy uuid>` / `chatcmpl-<proxy uuid>`, see section 6). The client records it as `server_id`.
4. A decoder-side HTTP error after the proxy has started its 200 response cannot be delivered as a status code. Expected client symptom: HTTP 200 followed by a truncated or empty body. The client classifies a stream that ends without a finish reason as `connection_error` with `error_kind="stream_incomplete"`. **[MOCK]** tested with an injected mid-stream disconnect; the real proxy symptom is **[GPU]**.
5. `min_tokens > 1` in the client body will reach the prefill worker together with the proxy's `max_tokens=1`. `SamplingParams` rejects `min_tokens > max_tokens` (`vllm/sampling_params.py:698-702`). The prefill leg would then fail in a background task the client never sees. Do not use `min_tokens` to force length through this proxy; use `ignore_eos` with `max_tokens`. Static inference; **[GPU]**.

---

## 2. `/v1/completions` streaming format

Each SSE message is `data: <json>\n\n` (`C/serving.py:443`).

### 2.1 Content chunk

Built at `C/serving.py:404-424`, serialized with `exclude_unset=True` at `C/serving.py:442`.

```json
{"id":"cmpl-<rid>","object":"text_completion","created":1700000000,"model":"<name>",
 "choices":[{"index":0,"text":"<delta text>","logprobs":null,"finish_reason":null,
             "stop_reason":null,"prompt_token_ids":null,"token_ids":null}]}
```

| Fact | Citation |
|---|---|
| Fields of the chunk / choice | `C/protocol.py:702-731` |
| `text` is the delta only (`output_kind=DELTA` when `stream`) | `C/protocol.py:402-404`, `C/serving.py:361-365` |
| There is no role-only first chunk on this endpoint | `C/serving.py:306-443` (no such branch) |
| Empty engine outputs before the first token are suppressed ("Chunked prefill case, don't return empty chunks") | `C/serving.py:373-379` |
| Consequence for a zero-token completion: its finish output has no text and no token ids while `previous_num_tokens` is 0, so no finish chunk is sent; the stream is the usage chunk (`completion_tokens: 0`, when requested) and `[DONE]`. The client classifies that as `invalid_zero_tokens` (checked before "no finish_reason"). **[MOCK]** tested | `C/serving.py:373-379`, `C/serving.py:401`, `C/serving.py:446` |
| Once a token has been sent the suppression no longer applies, so a finish chunk whose only token is the (non-detokenized) stop token is sent with empty `text` (section 8) | `C/serving.py:373-379` |
| `finish_reason` rides on the same chunk as the last delta; that chunk's `text` may be empty | `C/serving.py:329`, `C/serving.py:404-424` |
| `finish_reason` values come from `("stop", "length", "abort", "error", "repetition")` | `vllm/v1/engine/__init__.py:36`, `vllm/v1/engine/__init__.py:48-69` |
| `finish_reason == "error"` is converted to an in-stream error (see 2.4), not delivered as a finish chunk | `C/serving.py:330`, `G/serving.py:200-207` |

### 2.2 Token IDs and per-event token counts

| Fact | Citation |
|---|---|
| Request field `return_token_ids`: "In streaming mode, prompt_token_ids is included only in the first chunk, and token_ids contains the delta tokens for each chunk" | `C/protocol.py:171-180` |
| Per-chunk `choices[0].token_ids = as_list(output.token_ids)` when `return_token_ids` | `C/serving.py:417-421` |
| `prompt_token_ids` on the first chunk only | `C/serving.py:367-371`, `C/serving.py:416` |
| Request field `stream_options.continuous_usage_stats` adds `usage` (cumulative `completion_tokens`) to every chunk | `G/protocol.py:293-295`, `SV/utils/api_utils.py:289-301`, `C/serving.py:433-440` |
| `stream_options` is rejected unless `stream=True` | `C/protocol.py:578-589` |
| A chunk can carry more than one token: `--stream-interval` / request `stream_interval` batch tokens; first and last chunks are always sent immediately | `vllm/config/scheduler.py:213-217`, `vllm/engine/arg_utils.py:1776-1778`, `C/protocol.py:277-285`, `vllm/v1/engine/output_processor.py:253-255`, `vllm/v1/engine/output_processor.py:324-345` |
| A chunk can also carry more than one token with `stream_interval=1`: delta outputs are merged when the producer gets ahead of the consumer | `vllm/v1/engine/output_processor.py:53-79` |

So per-event token counts are obtainable in two server-provided ways: `len(choices[0].token_ids)` or the difference of consecutive cumulative `usage.completion_tokens`. The client records `n_tokens` only from one of these and records which (`n_tokens_source`); otherwise `n_tokens` is null. **[MOCK]** tested for both sources.

Cost note: `return_token_ids` puts the whole prompt's IDs into the first chunk (`C/serving.py:416`). For a 7K-token prompt that is extra first-chunk payload. The `run` subcommand therefore defaults to `continuous_usage_stats` for counts and leaves `return_token_ids` off; `smoke` (correctness gates) turns it on. The size of the effect is **[GPU]**.

### 2.3 Final usage chunk and `[DONE]`

Emitted only when `stream_options.include_usage` is true or the server runs with `--enable-force-include-usage` (`C/serving.py:458-462`, `SV/utils/api_utils.py:289-301`). Note that the server flag forces **both** include_usage and continuous usage (`SV/utils/api_utils.py:292-293`).

```json
{"id":"cmpl-<rid>","object":"text_completion","created":1700000000,"model":"<name>",
 "choices":[],"usage":{"prompt_tokens":512,"total_tokens":640,"completion_tokens":128}}
```

| Fact | Citation |
|---|---|
| `choices` is `[]`; serialized with `exclude_unset=False, exclude_none=True` | `C/serving.py:480-492` |
| `usage` fields | `SV/engine/protocol.py:135-140` |
| `usage.completion_tokens` is the sum of `len(output.token_ids)` over chunks | `C/serving.py:401`, `C/serving.py:445-451` |
| `usage.prompt_tokens_details.cached_tokens` only with `--enable-prompt-tokens-details` | `C/serving.py:453-456`, `vllm/entrypoints/launchers/cli_args.py:148-149` |
| Optional `metrics` object on this chunk: timing metrics with `--enable-per-request-metrics`, plus `metrics.speculative_decoding` when `--per-request-spec-decode-metrics` is `summary` or `detailed` | `C/serving.py:463-478`, `C/serving.py:487`, `G/protocol.py:100-129`, `vllm/config/observability.py:50-60`, `vllm/engine/arg_utils.py:1656-1659`, `vllm/entrypoints/launchers/cli_args.py:150-151` |
| `--per-request-spec-decode-metrics` requires `--speculative-config` | `vllm/config/vllm.py:1659-1666` |
| `--enable-per-request-metrics` is rejected together with `--disable-log-stats` | `vllm/entrypoints/launchers/cli_args.py:535-541` |
| Stream always ends with `data: [DONE]\n\n`, including after an in-stream error | `C/serving.py:503` |

The client stores the whole `metrics` object unparsed as `server_metrics` (its shape is declared experimental at `G/protocol.py:100-104`).

### 2.4 In-stream error event

```json
{"error":{"message":"Internal server error","type":"InternalServerError","param":null,"code":500}}
```

| Fact | Citation |
|---|---|
| Emitted as `data: <json>\n\n`, then `data: [DONE]` | `C/serving.py:497-503` |
| Body is `json.dumps(ErrorResponse.model_dump())` | `G/serving.py:183-198`, `G/serving.py:209-217` |
| HTTP status is already 200 at this point | `G/serving.py:169-174` (docstring: success status is returned before generation starts) |

The client maps this to terminal status `http_error` with `error_kind="sse_error_event"`, `http_status=200` and `error_code=<error.code>`. **[MOCK]** tested.

---

## 3. `/v1/chat/completions` streaming format

### 3.1 Role-only first chunk

Sent once per choice on the first engine output (`CH/serving.py:537-589`), serialized with `exclude_unset=True`:

```json
{"id":"chatcmpl-<rid>","object":"chat.completion.chunk","created":1700000000,"model":"<name>",
 "choices":[{"index":0,"delta":{"role":"assistant","content":""},"logprobs":null,"finish_reason":null}],
 "prompt_token_ids":null,"prompt_text":null}
```

| Fact | Citation |
|---|---|
| `delta` is `DeltaMessage(role=role, content="")` | `CH/serving.py:550-558` |
| `prompt_token_ids` is on this chunk when `return_token_ids` | `CH/serving.py:567-571` |
| With continuous usage this chunk carries `usage` with `completion_tokens=0` | `CH/serving.py:575-586` |
| Role defaults to `assistant` (`--response-role`) | `vllm/entrypoints/launchers/cli_args.py:110-111` |

This chunk has non-empty `choices` but no generated content. The client classifies it `role_only` and excludes it from content timestamps. **[MOCK]** tested.

### 3.2 Content chunk

```json
{"id":"chatcmpl-<rid>","object":"chat.completion.chunk","created":1700000000,"model":"<name>",
 "choices":[{"index":0,"delta":{"content":"<delta>"},"logprobs":null,"finish_reason":null,"token_ids":null}]}
```

| Fact | Citation |
|---|---|
| Without a parser: `DeltaMessage(content=delta_text)` | `CH/serving.py:677-679` |
| Delta fields: `role`, `content`, `reasoning`, `tool_calls` | `G/protocol.py:356-367` |
| With a reasoning parser, generated text can arrive in `delta.reasoning` instead of `delta.content` | `CH/serving.py:666-675`, `G/protocol.py:359` |
| Empty engine outputs before the first token are suppressed (zero-token completion: role chunk, then usage, then `[DONE]`; no finish chunk) | `CH/serving.py:656-662`, `CH/serving.py:684` |
| Per-chunk `token_ids` when `return_token_ids` (hidden when `include_reasoning=false` with a parser) | `CH/serving.py:702-706`, `CH/serving.py:748-761` |
| Continuous usage per chunk | `CH/serving.py:814-827` |
| The finish chunk carries the last delta and `finish_reason` (+ `stop_reason`); its content may be empty | `CH/serving.py:764-792` |

The client treats `delta.content` and `delta.reasoning` both as generated text (`text_len` = sum of the two lengths, also stored separately).

### 3.3 Final usage chunk, error event, `[DONE]`

| Fact | Citation |
|---|---|
| Final usage chunk has `choices: []` and `usage`; serialized with `exclude_unset=True, exclude_none=True` | `CH/serving.py:841-893` |
| Optional `metrics` on that chunk, same conditions as completions | `CH/serving.py:864-878`, `CH/serving.py:888` |
| In-stream error event, same body as 2.4 | `CH/serving.py:926-931`; also on parser creation failure `CH/serving.py:513-518` |
| `data: [DONE]\n\n` always last | `CH/serving.py:932-933` |

---

## 4. Sending a prompt as token IDs

| Fact | Citation |
|---|---|
| `CompletionRequest.prompt` accepts `list[int]` (and `list[list[int]]`, `str`, `list[str]`) | `C/protocol.py:52-58` |
| A non-empty list of ints is treated as one prompt | `vllm/renderers/inputs/preprocess.py:46-54` |
| It becomes `TokensPrompt(prompt_token_ids=prompt)` | `vllm/renderers/inputs/preprocess.py:129-138` |
| Tokenization is skipped when `prompt_token_ids` is present | `vllm/renderers/base.py:677-688` |
| Post-tokenization of an ID prompt is truncation (only when `truncate_prompt_tokens` is set), padding (only when a pad length is set) and a length check against the context length; otherwise the IDs pass through unchanged | `vllm/renderers/params.py:481-513`, `vllm/renderers/params.py:459-466`, `vllm/renderers/params.py:515-552`, `vllm/renderers/params.py:554-568` |
| `add_special_tokens` (default true) is a tokenization parameter; it is not applied to an ID prompt because tokenization is skipped | `C/protocol.py:117-123`, `vllm/renderers/base.py:677-688` |
| `ChatCompletionRequest` takes `messages`; it has no token-ID prompt field | `CH/protocol.py:220-223` |

Client design that follows: build prompts once with the server's `/tokenize` in chat mode (template applied), store the exact IDs, then replay through `/v1/completions` with `prompt: [ids]`. The reply's `usage.prompt_tokens` is compared with the stored count per request (`prompt_tokens_match`). **[MOCK]** tested. That `/tokenize` chat-mode IDs equal what `/v1/chat/completions` would feed the model for the same messages and kwargs is a reasonable reading of the shared renderer path (`SV/tokenize/serving.py:84-92` and section 9) but is **[GPU]**: check on Gate A by sending one chat request with `return_token_ids` and comparing `prompt_token_ids`.

---

## 5. `/tokenize` and `/detokenize`

| Fact | Citation |
|---|---|
| `POST /tokenize`, `POST /detokenize` on the vLLM server | `SV/tokenize/api_router.py:35-37`, `SV/tokenize/api_router.py:61-63` |
| Completion-style request: `{"model"?, "prompt": str, "add_special_tokens": true, "return_token_strs": false}` | `SV/tokenize/protocol.py:20-36` |
| Chat-style request: `{"model"?, "messages": [...], "add_generation_prompt": true, "return_token_strs": false, "continue_final_message": false, "add_special_tokens": false, "chat_template"?, "chat_template_kwargs"?, "tools"?}` | `SV/tokenize/protocol.py:46-114` |
| The request type is a union of the two shapes | `SV/tokenize/protocol.py:154` |
| `continue_final_message` and `add_generation_prompt` cannot both be true | `SV/tokenize/protocol.py:116-126` |
| Chat-style requests are rendered through the chat template with the server default kwargs | `SV/tokenize/serving.py:70-92` |
| No length limit is applied (`max_total_tokens=None`) | `SV/tokenize/protocol.py:38-43`, `SV/tokenize/protocol.py:146-151` |
| Response: `{"count": int, "max_model_len": int, "tokens": [int], "token_strs": [str] or null}` | `SV/tokenize/protocol.py:157-161`, `SV/tokenize/serving.py:119-124` |
| Detokenize request `{"model"?, "tokens": [int]}`; response `{"prompt": str}` | `SV/tokenize/protocol.py:164-180`, `SV/tokenize/serving.py:126-152` |
| Errors: JSON `{"error": ...}` with status `error.code` | `SV/tokenize/api_router.py:51-54`, `SV/tokenize/api_router.py:76-79` |
| A request-supplied `chat_template` (or `chat_template_kwargs.chat_template`) is refused unless `--trust-request-chat-template` | `vllm/renderers/online_renderer.py:678-697`, `SV/tokenize/serving.py:76-82` |

---

## 6. Request id

| Fact | Citation |
|---|---|
| The `X-Request-Id` request header, if present, is used as the base request id; otherwise the body field `request_id`; otherwise a random UUID | `SV/engine/serving.py:132-142` |
| Completions: `request_id = "cmpl-" + base`; engine request id is `f"{request_id}-{i}"` per prompt | `C/serving.py:141`, `C/serving.py:177` |
| Chat: `request_id = "chatcmpl-" + base`; sub-id only when there are several prompts | `CH/serving.py:314-316`, `CH/serving.py:339-341` |
| Body field `request_id` exists on both request models | `C/protocol.py:146-153`, `CH/protocol.py:398-405` |
| The streamed chunk `id` equals that `request_id` | `C/serving.py:405`, `CH/serving.py:562`, `CH/serving.py:796` |
| The header is read regardless of `--enable-request-id-headers`; that flag only adds `X-Request-Id` to the **response** | `SV/engine/serving.py:137-140`, `SV/middleware/register.py:38-41`, `SV/middleware/x_request_id.py:26-34`, `vllm/entrypoints/launchers/cli_args.py:357-358` |
| The native benchmark sends the lower-case header `x-request-id` | `B/lib/endpoint_request_func.py:145-146` |
| `/tokenize` ids: `tokenize-<base>` | `SV/tokenize/serving.py:66` |

The client sends `X-Request-Id: <run_id>-<request_id>` and the same value in the body `request_id`, and stores the chunk `id` as `server_id`. Direct to a vLLM worker the expected `server_id` is `cmpl-<run_id>-<request_id>`; the client records whether it matched (`server_id_matches_client`). **[MOCK]** tested. Through the Mooncake proxy it will not match (section 1).

---

## 7. Sampling fields for greedy decoding

| Fact | Citation |
|---|---|
| `temperature: 0` means greedy ("Zero means greedy sampling") | `vllm/sampling_params.py:305-308` |
| With `temperature < 1e-5` the server forces `top_p=1.0`, `top_k=0`, `min_p=0.0` | `vllm/sampling_params.py:29`, `vllm/sampling_params.py:612-617`, `vllm/sampling_params.py:863-866` |
| `0 < temperature < 0.01` is raised to 0.01 with a warning; it is not greedy | `vllm/sampling_params.py:30`, `vllm/sampling_params.py:557-565` |
| Unset sampling fields resolve as request, then server default, then OpenAI default (`temperature 1.0`, `top_p 1.0`, `top_k 0`, `min_p 0.0`, penalties neutral) | `C/protocol.py:302-311`, `C/protocol.py:351-359`, `CH/protocol.py:677-686`, `CH/protocol.py:720-728` |
| The server default comes from `model_config.get_diff_sampling_param()`, i.e. the model's generation config unless `generation_config="vllm"` | `C/serving.py:80`, `vllm/config/model.py:1847-1867` |
| `seed` is a request field | `C/protocol.py:66`, `CH/protocol.py:238`, `vllm/sampling_params.py:322-323` |
| With speculative decoding, `min_p` and `logit_bias` are rejected | `vllm/sampling_params.py:1182-1194` |

Consequence: a request that omits `temperature` does not get greedy and does not necessarily get `1.0`; it gets the served model's generation-config value. The client never relies on defaults: every sampling field it wants is sent explicitly and the payload template is written to the run manifest. For the "normal native speculative sampling" part of Gate B the sampling values have to be chosen and written down by the user; they are not chosen here.

---

## 8. `max_tokens`, `min_tokens`, `ignore_eos`

| Fact | Citation |
|---|---|
| Completions `max_tokens` default 16; explicit `null` is normalized to 16 | `C/protocol.py:63`, `C/protocol.py:430-436` |
| Chat: `max_tokens` is deprecated in favour of `max_completion_tokens`; the latter wins when both are set | `CH/protocol.py:229-234`, `CH/serving.py:343-352` |
| Effective limit is the minimum of `max_model_len - prompt_len`, the request value, the server override and a platform cap; when `prompt_len + max_tokens` exceeds the context the output budget is clamped silently, not rejected | `SV/utils/api_utils.py:169-205`, `vllm/renderers/params.py:208-220` |
| A prompt that fills the whole context leaves a budget of 0. A source comment calls the result "a silent zero-token generation", while `SamplingParams` rejects `max_tokens < 1`; which of the two the client would see is **NOT FOUND AT PIN** (not traced). Either way it is not a valid completion for this study | `vllm/renderers/params.py:222-241`, `vllm/sampling_params.py:688-693` |
| `max_tokens` larger than `max_model_len` on its own is rejected | `vllm/renderers/params.py:256-268` |
| Prompt longer than `max_model_len` raises | `SV/utils/api_utils.py:183-187`, `vllm/renderers/params.py:515-537` |
| `min_tokens` (default 0): minimum tokens before EOS or `stop_token_ids` can be generated; must be `<= max_tokens` | `C/protocol.py:85`, `CH/protocol.py:282`, `vllm/sampling_params.py:336-338`, `vllm/sampling_params.py:694-702` |
| `ignore_eos` (default false): keep generating after EOS | `C/protocol.py:84`, `CH/protocol.py:281`, `vllm/sampling_params.py:331-333` |
| The native benchmark sends `ignore_eos` only when set, and `max_tokens` (completions) / `max_completion_tokens` (chat) = requested output length | `B/lib/endpoint_request_func.py:129-136`, `B/lib/endpoint_request_func.py:206-218`, `B/lib/endpoint_request_func.py:386-396` |

Because of the silent clamp, the client never assumes the requested `max_tokens` was the effective cap; it records both the request value and `usage.completion_tokens`. Prompt targets must leave room: for the 7K class with 128 output tokens the rendered prompt must be at most `max_model_len - 128`. `pilot_client workload` records the server's `max_model_len` from the `/tokenize` response so this can be checked before a run.

### 8.1 The stop token (natural EOS): counted, not detokenized

Corrected 2026-12-02. The earlier text said "NOT FOUND AT PIN"; it is traceable in the pinned source:

| Fact | Citation |
|---|---|
| Sampling EOS (or a `stop_token_ids` token) finishes the request as `FINISHED_STOPPED`, i.e. `finish_reason="stop"` | `vllm/v1/core/sched/utils.py:104-112` |
| The output processor passes `stop_terminated = (finish_reason == STOP)` to the detokenizer | `vllm/v1/engine/output_processor.py:768-769` |
| With `include_stop_str_in_output=False` (default, `vllm/sampling_params.py:381`) the detokenizer removes the last token before decoding and appends its id afterwards: the stop token adds no text | `vllm/v1/engine/detokenizer.py:107-127` |
| The streamed output's `token_ids` are the engine's new token ids, which include the stop token | `vllm/v1/engine/output_processor.py:357` |
| `previous_num_tokens += len(output.token_ids)` per chunk; final `usage.completion_tokens = sum(previous_num_tokens)`: the stop token is counted | `C/serving.py:401`, `C/serving.py:446`; chat `CH/serving.py:684`, `CH/serving.py:896` |
| That finish chunk is not suppressed, because `previous_num_tokens > 0` by then | `C/serving.py:373-379`, `CH/serving.py:656-662` |

So, with one token per chunk, a natural-EOS reply ends with a chunk `{"text": "", "finish_reason": "stop", "token_ids": [<eos>]}` that carries one counted token and no text. With multi-token chunks (`stream_interval`, merged deltas, or speculative decoding accepting several tokens in one step) the stop token can share a chunk with text-bearing tokens; then that chunk has text. Whether the stop token arrives alone therefore depends on the configuration. Static reading; **[GPU]** confirm on Gate A with one natural-EOS request using `return_token_ids`.

Measurement consequence (review finding P1-1): under `content_rule="text"`, `l` is the last text event, which excludes the trailing EOS event, while `usage` includes the EOS; `(l - f)/(n - 1)` then divides `n - 2` observed intervals by `n - 1` (−50% at `n = 3`, −0.8% at `n = 129`), and differently per configuration. The client therefore (a) defaults to `content_rule="token"`, under which the EOS event is content-bearing and `n` is `usage.completion_tokens` exactly as in the contract, and (b) under `text` counts `n` only over the events from the first content event up to and including the event at `l`. See section 10. The mock's default natural-EOS shape follows this table.

---

## 9. `chat_template_kwargs`

| Fact | Citation |
|---|---|
| Chat request field `chat_template_kwargs: dict` "Additional keyword args to pass to the template renderer" | `CH/protocol.py:366-372` |
| Same field on chat-style `/tokenize` | `SV/tokenize/protocol.py:93-99` |
| Server-wide default `--default-chat-template-kwargs '<json>'`; request values take precedence. The field docstring gives `'{"enable_thinking": false}'` as the Qwen3 example | `vllm/entrypoints/launchers/cli_args.py:104-109`, `vllm/entrypoints/launchers/cli_args.py:237-238`, `CH/serving.py:192-202` |
| `reasoning_effort` on a chat request sets `enable_thinking` unless the caller already supplied it | `CH/protocol.py:626-639` |
| `/v1/completions` has no `chat_template_kwargs` field; if sent it is an ignored extra field | `C/protocol.py:48-287`, `SV/engine/protocol.py:37-39` |

For this pilot the thinking switch is applied where the prompt is rendered, i.e. in the `/tokenize` call that builds the workload (`pilot_client workload --chat-template-kwargs '{"enable_thinking": false}'`), and the resulting IDs are replayed. The pinned documentation states that Qwen3-series reasoning "is enabled by default" and is disabled with `enable_thinking=False` in `chat_template_kwargs` (`docs/features/reasoning_outputs.md:37`, example at `docs/features/reasoning_outputs.md:221-227`). That the chat template shipped with the exact target revision honours it is a property of the model repository, not of this checkout: **[GPU]** check on Gate A by diffing `/tokenize` output with and without the kwarg (the mock test `test_chat_template_kwargs_reach_the_server` shows only that the client sends it).

---

## 10. Metric definitions used by the native benchmark (for later reconciliation)

Request side (`B/lib/endpoint_request_func.py`):

| Quantity | Native definition | Citation |
|---|---|---|
| start `st` | `time.perf_counter()` immediately before `session.post`, i.e. at dispatch, after any concurrency semaphore | `B/lib/endpoint_request_func.py:228-229` (completions), `B/lib/endpoint_request_func.py:406-407` (chat), `B/serve.py:975-985` |
| `ttft` | first SSE data message with non-empty `choices`, minus `st` | `B/lib/endpoint_request_func.py:258-266` (completions), `B/lib/endpoint_request_func.py:433-438` (chat) |
| `itl` | one entry per later message with non-empty `choices`: time since the previous such message | `B/lib/endpoint_request_func.py:268-272` (completions), `B/lib/endpoint_request_func.py:440-447` (chat) |
| `latency` | last message with non-empty `choices`, minus `st`; the trailing usage chunk does not advance it | `B/lib/endpoint_request_func.py:274-277`, `B/lib/endpoint_request_func.py:287` (completions), `B/lib/endpoint_request_func.py:445-451`, `B/lib/endpoint_request_func.py:462` (chat) |
| `output_tokens` | `usage.completion_tokens` from the usage chunk | `B/lib/endpoint_request_func.py:274-275` (completions), `B/lib/endpoint_request_func.py:448-449` (chat) |
| `success` | true iff at least one `choices` message was received on HTTP 200 | `B/lib/endpoint_request_func.py:278-285` (completions), `B/lib/endpoint_request_func.py:454-461` (chat) |
| SSE comments | skipped (`message.startswith(":")`) | `B/lib/endpoint_request_func.py:244-248`, `B/lib/endpoint_request_func.py:421-425` |
| request id | header `x-request-id` | `B/lib/endpoint_request_func.py:145-146` |

Aggregation (`B/serve.py`):

| Quantity | Native definition | Citation |
|---|---|---|
| output length | `output_tokens`, else re-tokenized text (or 1 without a tokenizer) | `B/serve.py:607-622` |
| TPOT | `(latency - ttft) / (output_len - 1)` if `output_len > 1` | `B/serve.py:625-629` |
| TPOT for goodput when `output_len <= 1` | 0 | `B/serve.py:630-631` |
| goodput test | request is good iff every configured SLO (`ttft`, `tpot`, `e2el`, given in ms) is `>=` the request's value | `B/serve.py:640-663` |
| `request_goodput` | `good_completed / dur_s` | `B/serve.py:750` |
| `dur_s` | wall time from the start of dispatch until `asyncio.gather` of all requests returns, i.e. until the last completion | `B/serve.py:1011`, `B/serve.py:1081`, `B/serve.py:1090`, `B/serve.py:1168` |
| arrivals | gamma inter-arrivals, `shape=burstiness`, `scale=1/(rate*burstiness)`; then all delays are rescaled so the last arrival is at `N/rate` | `B/serve.py:474-479`, `B/serve.py:484-497` |
| client queue time | `start_time - request_arrival_time`, reported separately | `B/serve.py:982-984` |
| spec-decode counters | read from `/metrics`, lines starting `vllm:spec_decode`, names ending `_total` | `B/serve.py:196-255` |

### Differences from the project's measurement contract (pilot-plan.md "Measurement contract")

1. **TTFT origin.** Native: dispatch (`f - s`). Contract: scheduled arrival (`f - a`), with `f - s` retained "to reconcile native benchmark output". The client stores both.
2. **Chat role-only chunk.** The native chat parser takes the first message with non-empty `choices` (`B/lib/endpoint_request_func.py:433-438`). On the chat endpoint that is the role-only chunk (`CH/serving.py:550-558`). The native chat TTFT is therefore the arrival of the role chunk, and its first `itl` entry is the role-to-first-content gap. The contract excludes role-only events. `pilot_client.metrics.native_style_times()` reproduces the native rule from the same raw events so the two can be put side by side. **[MOCK]** tested that the two differ. Whether the role chunk precedes the first token by a visible margin on the real server is **[GPU]**.
3. **Last timestamp.** Native: last `choices` message, which is the finish chunk even if its text is empty. Contract/experiment-review: "the last content arrival, not a later usage or DONE message". With `content_rule="token"` (default) a finish chunk that carried a token (e.g. the stop token, section 8.1) is a content arrival; with `content_rule="text"` it is not, and `n` for TPOT is then restricted to the tokens up to `l`. See the decision note below.
4. **TPOT for one-token output.** Native: 0 for goodput. Contract: undefined, vacuously satisfied. Same qualification outcome; different reported value (the client reports null).
5. **Zero tokens.** Native: can count as success if any `choices` chunk arrived. Contract: invalid.
6. **In-stream error.** Native: an error event has neither `choices` nor `usage`, so it is ignored; the request is still `success` if any chunk arrived earlier. Client: `http_error`.
7. **Goodput denominator.** Native: time to last completion. Contract: fixed `T_arrival + T_drain`. The client reports both, under different names (`G` and `alt_last_completion`), never mixed.
8. **Arrival process.** Native rescales the sampled arrivals to end exactly at `N/rate` and draws from `np.random`. The client samples over a fixed window `[0, T)` with no rescaling. Gamma parameterisation is the same: `CV^2 = 1/burstiness`.
9. **ITL vs content-chunk gaps.** Native `itl` has one entry per chunk, not per token (`B/lib/endpoint_request_func.py:268-272`, `B/lib/endpoint_request_func.py:440-447`). The client calls the same thing "content-chunk gap" and never divides a chunk's gap across its tokens.
10. **Same-read events.** Several SSE messages can be completed by one network read; they then carry one arrival time. A relaying proxy makes this more likely because it forwards raw byte chunks (`PX:307`, `response.aiter_bytes()`). The native parser would record a 0.0 `itl` for each such message. The client stores the read index per event (`events[].read`) and, for gap statistics, merges consecutive content events of one read into one arrival (token counts summed); the summary reports how many events were merged (`same_read_coalescing`). Raw events are unchanged in the records.

### Decision the user still has to freeze: `content_rule`

pilot-plan.md says "freeze the handling of whitespace and template/control tokens". Two rules are implemented; the choice is recorded in every summary. **Default changed to `token` on 2026-12-02 (review finding P1-1), pending user confirmation.**

- `token` (default): an event is content-bearing iff the server reported at least one generated token on it (`token_ids` or continuous-usage delta). `n` is `usage.completion_tokens`, as in the contract. Requires per-event counts (`run` requests `continuous_usage_stats` by default; `smoke` also requests `return_token_ids`); requests without them are reported as not evaluable instead of silently falling back. The chat role-only chunk needs no count: it is built before any token and has no `token_ids` (`CH/serving.py:537-589`).
- `text` (sensitivity): an event is content-bearing iff it carries non-empty generated text (`text`, `delta.content` or `delta.reasoning`). Whitespace-only text counts as content. An event with tokens but empty text (the stop token, section 8.1, or a special token removed by `skip_special_tokens`) is not content. Because `l` then excludes a trailing EOS event, `n` for TPOT counts only the tokens of the events from the first content event up to and including the event at `l` (`n_tpot` in the per-request metrics). Without per-event counts this is possible only when no token-capable event lies outside `[f, l]`; otherwise the request is not evaluable.

Under `text`, a successful completion whose only token produced no text (a one-token natural-EOS reply) has no content arrival; it is reported in `success_without_content_event` and does not qualify. Under `token` it is a one-token success: TTFT applies, TPOT is vacuous. A token-bearing empty-text first event sets `f` under `token` but not under `text`.

---

## 11. Prometheus `/metrics` (only what the generic scraper relies on)

| Fact | Citation |
|---|---|
| `/metrics` is mounted on the vLLM server | `SV/instrumentator/metrics.py:56-81` |
| Example metric names registered at the pin: `vllm:prompt_tokens`, `vllm:generation_tokens`, `vllm:request_success` (label `finished_reason`), `vllm:time_to_first_token_seconds` (histogram); common labels `model_name`, `engine` | `vllm/v1/metrics/loggers.py:747-751`, `vllm/v1/metrics/loggers.py:798-802`, `vllm/v1/metrics/loggers.py:807-819`, `vllm/v1/metrics/loggers.py:930-935`, `vllm/v1/metrics/loggers.py:499` |
| Counters are read by the native benchmark with a `_total` suffix | `B/serve.py:221-228` |

The exact exposition text (suffixes `_total`, `_bucket`, `_sum`, `_count`, `_created`) is produced by the `prometheus_client` dependency, not by code in this checkout: **NOT FOUND AT PIN** beyond the `_total` use above. `pilot_client.promscrape` therefore parses the text format generically and does not hard-code metric names. **[MOCK]** tested against mock output; real output is **[GPU]**.

---

## 12. What the mock implements from the above

`tools/mock_server.py` follows sections 2, 3, 5, 6, 8.1 and the error shapes. A natural EOS (`finish_reason="stop"`) is sent as in 8.1: the stop token is counted and contributes no text (`stop_token_text=True` restores the old unrealistic shape); a zero-token completion sends no finish chunk (section 2.1). It does not model a tokenizer, a chat template, sampling, an EOS decision, scheduling, or any KV transfer. Its `/tokenize` is a deterministic word-level stand-in. Passing tests against it are **[MOCK]** only.
