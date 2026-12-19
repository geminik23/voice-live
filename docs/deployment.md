# Running and deployment

## Supported platforms and build prerequisites

The `voice-live` library and the browser example server target **native execution on Linux, Windows, and macOS**. They should not depend on a particular developer's OS, shell, or absolute paths. This applies both to the default build with the `framework` feature and to the core build without it. The library is a server-side Rust runtime; the browser is the demo client. This support scope does not imply that the Rust library supports WASM.

- All platforms: install stable Rust with rustup and the native build tools for your target. `cargo` and `rustc` must be available on your shell's PATH. The runtime explicitly enables Rustls's `ring` crypto backend for WSS; certificate verification and WebPKI trust roots remain enabled.
- Linux: install your distribution's build tools, including a C/C++ compiler and linker.
- Windows: for the MSVC target, install the Visual Studio Build Tools C++ components and Windows SDK. Windows ARM64 additionally needs a Clang compiler on PATH for `ring`. You can run directly from PowerShell; Git Bash, WSL, and Docker are not required. Shell-specific PATH setup belongs to the development environment, not hardcoded library configuration.
- macOS: install native build tools such as Xcode Command Line Tools.
- Node.js is used to validate the browser script; it is not required to run the Rust server.

Distinguish supported targets from actual validation results. Check OS, CPU architecture, Rust target, and browser separately; see [platform validation](testing.md#platform-validation) for current evidence and procedures.

## Running locally (no API keys required)

Run this command from the repository root; it is the same in Bash, Zsh, and PowerShell.

```bash
cargo run -p browser-example -- --config examples/browser/configs/en/voice-runtime.yaml
# Open http://localhost:8080 → Start session
```

`configs/en/` and `configs/ko/` are complete language sets: each holds the keyless `voice-runtime.yaml`, `voice-runtime.cartesia.yaml`, and the `restaurants.yaml` the demo reservation backend loads (`--restaurants <path>` overrides it). Both use the same language-neutral agent specs under `examples/browser/agents/`. If `--config` is omitted, the browser executable selects `configs/ko/voice-runtime.yaml` under its own manifest directory; this example-program choice does not install Korean library defaults. For a library-only check without a browser, run `cargo run --example quickstart`.

Paths are resolved as follows:

- Relative paths passed to `--config` are relative to the **process working directory**. From another directory, supply the correct relative or absolute path.
- Relative `agents.*.spec` paths loaded with `VoiceRuntimeConfig::from_file` are relative to the **config file's directory**. `from_yaml_str` does not adjust these paths.
- The browser example serves its own `examples/browser/web/` directory. A relative path set via `VOICE_WEB_DIR` is relative to the working directory.
- Relative `observability.event_log_dir` paths are also relative to the working directory, independent of Cargo's build output location.

Use portable relative paths such as `../../agents/reservation.yaml` in shared YAML. `/` separators also work on Windows. Configure OS-specific absolute paths on each host instead of fixing them in the repository. Quote CLI paths containing spaces and match filename case exactly for case-sensitive filesystems such as those commonly used on Linux.

The keyless configs use `asr.provider: inject`, `dev.allow_text_injection: true`, and `agents.interaction.enabled: true`. Each supplies automatic resources in its language and a keyless mock reply (`speech.mock_reply`), but no text-rule fallback. If the semantic provider is unavailable, the session uses neutral timing and control rather than guessing language-specific meaning. The mock reply asks for reservation details rather than asserting invented availability. With `OPENAI_API_KEY` set, the task agent writes its own replies in the configured `tts.language`.

- Text typed in the input box at the bottom of the page becomes the user's utterance. It follows the same commit → agent → claim gate → TTS → playback path as speech.
- With the microphone enabled, you can also check full-duplex behavior such as duck/resume/abort using mock TTS.
- `allow_text_injection` works with **all** ASR providers, so you can use `provider: together` for real recognition while reproducing scenarios with text.

### Browser requirements and current limitations

The browser must support WebSocket, Web Audio, AudioWorklet, and `getUserMedia`. Microphone access requires browser and OS permissions and a secure context. For local development, use `http://localhost:8080`; for access from another device, use HTTPS/WSS. Currently, `Start session` requests microphone permission even when using only text injection. If permission is denied, the page closes the session socket, shows `microphone blocked` with a note in the log, and re-enables Start; allow the microphone for the site and start again. The sample `mock` TTS emits silent PCM, so it cannot verify that natural speech is audible.

The web client sets `ws.binaryType = 'arraybuffer'` and decodes the `ArrayBuffer` directly. `node --test examples/browser/tests/web_playback.test.cjs` checks the real inline script's WebSocket initialization, binary PCM delivery, and ACK after simulated playback completes. It covers more than `node --check` (syntax only), but does not guarantee actual audio output or microphone permission behavior in a browser/OS combination.

<a id="manual-browser-playback-ack-check"></a>

### Manual browser playback ACK check without API keys

1. From the repository root, run the `cargo run -p browser-example -- --config ...` command above. Without real keys configured, the sample uses inject ASR, mock TTS, a mock task agent, and neutral semantic fallback. If `OPENAI_API_KEY` is set, the task agent or the independently configured semantic provider can call a real LLM and transmit transcript/context text. Use a separate shell without the key for a key-free check.
2. On the same computer, open `http://localhost:8080` in a browser, then open developer tools to **Console** and **Network → WS → `/api/voice/ws` → Messages/Frames**.
3. Click **Start session** and allow microphone access. The example opens the microphone even when using only text injection. A remote browser not on `localhost` requires HTTPS/WSS.
4. Type `I'd like to book a table.` into the text input at the bottom and click **Send**. Check that received frames include `speech_started`, binary PCM chunks, and `speech_done` in that order. After playback ends, check sent frames for `playback_chunk_completed` and `playback_completed`. The Console should have no `TypeError`. Mock TTS is silent, so the chunks play without audible speech.
5. If this fails, check Console errors, WS frames, `provider_error` in the server logs, and `target/voice-traces/<date>/<session>/events.jsonl`. Stop the test with Ctrl+C in the server terminal.

This is a manual verification procedure, not a report of a completed run. Check real microphone input, device-specific sample rates, output devices, and barge-in separately for each OS/browser combination. Running the server on one OS does not validate browsers on other operating systems.

## Real providers

Linux/macOS Bash or Zsh, or Windows Git Bash:

```bash
export TOGETHER_API_KEY=...     # Nemotron streaming ASR
export DASHSCOPE_API_KEY=...     # Qwen realtime TTS
export QWEN_VOICE_ID=...        # TTS voice (variable referenced by tts.voice_env)
export OPENAI_API_KEY=...       # Task/Interaction Agent LLM
```

Windows PowerShell:

```powershell
$env:TOGETHER_API_KEY = "..."
$env:DASHSCOPE_API_KEY = "..."
$env:QWEN_VOICE_ID = "..."
$env:OPENAI_API_KEY = "..."
```

In `examples/browser/configs/<language>/voice-runtime.yaml`:

```yaml
asr:
  provider: together
tts:
  provider: qwen
agents:
  interaction:
    enabled: true    # Semantic interpretation uses the configured model
  task:
    spec: ../../agents/reservation.yaml
```

After approving provider access, external transmission, and charges, select the individual contracts for this Together/Qwen combination. The Together Korean STT contract additionally requires a consented `VOICE_KOREAN_FIXTURE`; the Qwen TTS contract sends synthetic text and needs an approved voice, not an input WAV. These tests check their fixed Korean inputs, not every language supported by a provider:

```sh
cargo test --locked --test provider_contracts together_nemotron_korean_contract -- --ignored --exact --nocapture
cargo test --locked --test provider_contracts qwen_tts_korean_streaming_contract -- --ignored --exact --nocapture
```

Do not run the entire ignored suite to check one provider combination. In particular, the [English Cartesia contracts](testing.md#english-provider-only-validation) have a separate TTS-then-STT fixture dependency.

For an unverified provider combination, start diagnosis with the `provider_error` events in the logs and `target/voice-traces/<date>/<session>/events.jsonl`.

### When the example sends data out and can incur charges

Each of these happens on its own; changing one setting can start external calls even if everything else is still mock.

- **Semantic interpretation:** with `agents.interaction.enabled: true` (the default sample) and `OPENAI_API_KEY` present, each candidate utterance and the recently heard assistant text go to the model, even when the task agent is mock.
- **Task agent:** with `agents.task.spec` set and `OPENAI_API_KEY` present, every committed turn goes to the model.
- **Speculative reads and deep work:** off in the sample. Enabling `agents.speculative` or `agents.deep` adds model calls of their own.
- **Premade warmup:** the default sample has `tts.premade.enabled: true`. With mock TTS this is free, but switching `tts.provider` to `qwen` or `cartesia` synthesizes every premade phrase at startup, before any browser connects.
- **Real ASR/TTS:** a network ASR streams microphone audio from session start, and a network TTS is called for every spoken act.

A built-in network provider also needs an explicit `asr.locale` or `tts.language`; startup fails without one.

## Cartesia streaming STT and TTS

`examples/browser/configs/<language>/voice-runtime.cartesia.yaml` selects Cartesia Ink Whisper manual streaming STT and native Sonic TTS. The default configuration stays keyless. For typed-input TTS-only diagnosis, use `examples/browser/configs/ko/voice-runtime.cartesia-tts.yaml` instead; this Korean diagnostic configuration deliberately keeps inject ASR.

Set `CARTESIA_API_KEY`, `CARTESIA_VOICE_ID`, and `OPENAI_API_KEY` in your server environment, then run:

```sh
cargo run -p browser-example -- --config examples/browser/configs/en/voice-runtime.cartesia.yaml
```

For Bash/Zsh/Git Bash, use `export CARTESIA_API_KEY=...` and `export CARTESIA_VOICE_ID=...`; for PowerShell, use `$env:CARTESIA_API_KEY = "..."` and `$env:CARTESIA_VOICE_ID = "..."`. Keep secrets out of committed files and browser code. The existing reservation task agent requires the OpenAI key; a failed task-spec probe is not silently replaced by a mock agent in this live-provider setup. The full configuration captures microphone audio; the TTS-only configuration still requests browser microphone permission but uses typed input for recognition. The server does not automatically load a `.env` file: export the variables into its process environment. If keys are assigned by PowerShell `$PROFILE`, launch the command from that profile-loaded PowerShell session; a previously launched editor shell does not inherit later profile assignments. A separate `.env` file is not required.

The Cartesia configs explicitly select `ink-whisper`, 16 kHz mono `pcm_s16le`, locale `ko-KR` or `en-US` (sent as the primary code `ko` or `en`), and `manual_commit: true`; local VAD enqueues finalizes without pausing PCM for acknowledgements. TTS selects `sonic-3.6`, raw mono PCM16 at 24 kHz, `ko` or `en`, and zero managed text buffering delay. Both use API version `2026-08-14`. Premade warmup is disabled; enabling it can incur synthesis costs at startup. STT traffic may begin at browser session start, before a complete utterance. Microphone audio and conversation text leave the host and can incur Cartesia/OpenAI charges. Approve account/voice use, cost limits, fixture consent, and data transmission before running; zero-data-retention is not assumed for a standard account.

Run individual [ignored STT and TTS contracts](testing.md#cartesia-provider-regressions-and-paid-contracts) only after approval, then validate the chosen combination in the browser. Korean STT requires a consented WAV through `VOICE_KOREAN_FIXTURE`; English STT reuses the WAV generated by the English TTS contract, which must run first. TTS requires an approved voice, not an input recording. These contracts do not call the LLM. Socket upgrade is send-readiness, not proof of model/voice compatibility.

Offline tests cover both adapters in one runtime. Dated evidence includes the [English provider-only checks](testing.md#english-provider-only-validation), Korean microphone/speaker conversation on Windows Edge, and synthetic-input English conversation checks described in [platform validation](testing.md#evidence-available-so-far). These observations do not establish arbitrary language/voice quality, other devices or deployments, long-running stability, or all silence/overlap/cancellation cases. They also do not establish execution of the two named Korean ignored contracts. FIFO transcript/flush attribution remains an integration assumption, not a vendor guarantee. See [STT boundaries and limits](configuration.md#cartesia-stt) and [TTS continuations](configuration.md#cartesia-tts).

## Host-supplied speech providers

A host can inject `Arc<dyn StreamingAsr>` and `Arc<dyn StreamingTts>` through `SpeechProviders` and `VoiceRuntime::build_with_providers`. See [injected settings and migration](configuration.md#injected-provider-settings-and-migration) and the [module contracts](modules.md#asr-tts). Factories are shared but each session/response has its own stream and control owner. No web framework, provider registry, or dynamic plugin loader is added to the library.

Legacy serial ASR implementations still compile for standalone `open`, but runtime injection requires a real independent duplex boundary. Legacy whole-text TTS factories are bridged once as `Buffered`; a native provider reports `Incremental` and implements append/finish with bounded input, owner-enforced absolute deadlines, cancellation-safe output, and Drop cleanup. `synthesize_via_text_stream` preserves a native provider's control owner for standalone whole-text calls. Standalone provider audio is not an evidence-authorized runtime speech path: runtime acts must still pass the Claim Gate.

Together uses its documented `session.created` readiness and JSON/base64 PCM protocol at `wss://api.together.ai/v1/realtime`. The previous explicit endpoint string in older config files must be updated. Documentation conformance and local socket tests are not paid-provider verification. Qwen keeps its whole-text/buffered behavior; no native text append support is asserted.

## Host language and response policies

Use `VoiceRuntime::build_with_policies(config, providers, RuntimePolicies)` to supply a pure shared `TextAnalyzer`, per-session slot-extractor factory, or trusted `SpeechRenderer`, and, with `framework`, the task and speculative tools (`with_task_tools`, `with_speculative_tools`). The library ships no business tools: a task spec that names a tool the host did not supply fails when the session's agent is built. `RuntimePolicies` is `#[non_exhaustive]`; build it from `RuntimePolicies::default()` and the `with_*` methods. Pass `None` for `providers` to retain built-in factories. Explicit host overrides take precedence. Without a slot override, semantic mode uses model-proposed slot updates and does not install `slot_fallback`, even if the model is unavailable; compatibility mode uses the configured extractor or fallback. Direct sessions expose matching builder injection points and `try_build` validation. The library adds no locale negotiation or transport dependency.

`RuntimePolicies::with_session_policy` takes a factory from `(SessionId, ClockRef)` to `Arc<dyn SessionPolicy>`. It runs once per session. For direct composition give the same instance to `VoiceSessionBuilder::with_session_policy` and `VoiceAgentHooks::with_session_policy`, and wrap each main tool with `hooks.bind_tool`. A custom agent must separately guard its own effects. The hook does not secure unrelated SDK facilities or unbound tools. The adapter's per-turn sender identifies execution provenance, not an authenticated user. Policy callbacks are synchronous: use bounded local state, not network calls. The policy selects a source, verifies the expression and can delegate receipt checks to the supplied renderer. Omitting the policy preserves the original renderer contract.

### Configured work sessions

`VoiceRuntime::build_with_policies` accepts [separate role specs](configuration.md#configured-conversation-and-work) and `RuntimePolicies::with_work_host`. The factory receives a session ID and monotonic clock and must create a fresh `WorkHost`. Register task tools with `with_task_tools`; YAML does not grant permission. `create_session` constructs and checks both roles before starting the session. `with_role_models` can supply providers by role instead of resolving YAML credentials. Keep model state isolated and do not share an agent or mutable host authority between clients.

The browser binary selects `ReservationWorkHost` for `voice-runtime.conversation.yaml`. The example keeps the existing exact typed code requirement and uses a constrained vocabulary for general speech. Side answers use verified committed details, not booking authority. These configurations use mock audio but can send transcripts, recent inputs, heard text, committed slots and verified business context to OpenAI using `OPENAI_API_KEY`, incurring charges. They are experimental, not a verified live dialogue setup. Use synthetic data and the [offline test](testing.md#configured-role-integration) instead for a credential-free exercise.

In the configured browser demo, a prepared `BOOK` prompt belongs to the active task and is not a usable code yet. Resuming speech may release that prompt within its original deadline. It must play in full before the next exact typed code is eligible. Changing the approval scope, interrupting the question or letting it expire prevents approval. Delayed delivery does not extend the deadline. An invalidated question needs a fresh confirmation; the runtime does not automatically reissue it.

### Direct work sessions

`VoiceSessionBuilder::for_work(config, playback, tts, task, conversation, policy)` is an explicit Rust composition path. With `agents.conversation.enabled` off, direct composition uses host-supplied decisions. The original example configurations use the single-main path. The host supplies the semantic interpretation, both agents and business checks; the library does not automatically delegate from ordinary agent output.

1. Create a fresh `WorkPolicy::new(host)` for this session. `WorkHost::decide` maps validated semantic assessments to a `Decision` with an independent speech preference. `conditions` returns normalized lookup and approval values or `None` for unresolved conditions. Explicitly propose a revision for changes, and distinguish withdrawing a candidate from cancelling work. The host must not take model-selected IDs as authority.
2. Supply independent `WorkAgent` instances. For the framework use separate runtimes, hooks and owned memories via `AiAgentsCognitiveAgent::with_turn_memory`. Create each set of hooks with `VoiceAgentHooks::with_session_policy` using the same work policy. Bind every task tool with its hooks, declare its effect, and install no tools on the conversation role. Do not expose unbound tools, MCP, spawning or other out-of-band effects. The library cannot inspect arbitrary custom agents or secure those paths. Never reuse a role across sessions.
3. Install a semantic `InteractionBrain` with `with_interaction_brain` and call `try_build`. A missing semantic provider, another session policy or conflicting role binding is an error. Run and feed the session using the existing channels. Treat the bounded recent inputs and heard text in `context.voice.brief` as data, never as privileged instructions. They may be sent to the host's model provider.
4. Implement `review` and `current` for both authors. Validate values and claims, including plain text, against the relevant evidence. Only explicit repeats may use `ReplySource::Previous`; revalidation does not extend expiry. `facts` supplies bounded verified state, never generated text or raw tool output. Keep callbacks local, bounded and non-reentrant. Do not block on external I/O inside them.
5. `authorize` denies by default. Verify the actor, exact final arguments and approval scope, and enforce expiry, revocation and deduplication atomically at the effect. Implement `revoke` independently of `delivered`. Maintain a local receipt lookup in `effect` and retain the policy for `reconcile` after an uncertain write. The host owns durable reconciliation, including after disconnect. Do not treat an absent receipt as failure.

See [work lifetimes](architecture.md#independent-work-and-execution-lifetimes) and [offline composition tests](testing.md#conversation-continuity-and-execution-isolation). There is no persistent task queue, automatic compensation, or automatic resumption of an interrupted result.

### Demo booking approval

The browser binary installs `ReservationPolicy` for both language examples. Use synthetic data. This is a nonpersistent example, not an authentication or payment system. A live LLM can receive the typed code as part of the transcript, and live synthesis receives the confirmation question. Do not use a real credential. Silent mock TTS cannot convey an approval code; use the offline test in [testing](testing.md#session-policy-regressions) to exercise this path without providers.

1. Request an available date, time and party size. The host reports only the returned options. An empty list is not availability. Select a returned option and include the exact demo name in the message proposing confirmation. The name must be in the first 1024 characters of that committed input, with at most 48 letters, spaces or hyphens. A changed request can require a fresh lookup.
2. Wait until the entire question has played. Check the restaurant, date, time, party size, name and window request. To approve, use the existing text box (`dev.allow_text_injection: true`) to send exactly `BOOK ` followed by the six announced digits as the next input. The deadline is 60 seconds from question construction or the original record expiry, whichever is earlier. A spoken code, an interrupted question, other intervening input or an expired code does not grant permission. Ask for a fresh confirmation instead. The demo relies on the client reporting playback truthfully.
3. The tool accepts only the booking details, not `confirmed` or `idempotency_key`. The host binds the approved details to one session and operation. At the write boundary it checks the sender, expiry and arguments again under the store lock. Identical attempts within that permission return the same record; changed arguments are rejected. `last_reservation()` lets the host look up the last attempted operation after response loss. Absence is not a failure receipt; do not retry an unknown effect automatically.
4. The host checks the resulting receipt against the stored record and reads the last four characters of the confirmation ID. A repeat request uses `repeat_reserved` with the retained observation, not another write or a null outcome. The cache holds one validated result for at most 120 seconds, shortened for confirmation. Another main tool start or authoritative slot change clears it. A missing or expired record cannot authorize a repeat.

The example accepts a bounded composition of greetings and clarification questions in English and Korean. Other free text can be rejected even when harmless. Business `text` is not trusted: the host constructs the expression for `availability_checked`, `confirmation`, `reserved`, `repeat_reserved` or a committed `party_size`. A `confirmation` proposal also includes a `booking` object with the exact tool fields. A successful lookup alone never permits a write. No new wire message or YAML approval switch is involved.

The shipped `gpt-5.4-mini` task spec still uses server-local `datetime` and parallel transition judgments. The judge sees the current message and runtime context rather than the full history; only `executing` exposes the write tool. This routing is not authorization. Earlier live checks observed about 1–5 seconds per turn with parallel routing versus 2–9 seconds and 3 empty replies in 9 turns with post-reply judgments. Those observations predate the guarded policy and do not verify the new prompt. Configure `tts.language`, `asr.locale` and automatic speech resources together.

## Environment variables

| Variable | Purpose | Default |
|---|---|---|
| `VOICE_BIND_ADDR` | Browser example bind address | `0.0.0.0:8080` |
| `RUST_LOG` | Tracing filter | `info` |
| `TOGETHER_API_KEY` | ASR | - |
| `DASHSCOPE_API_KEY` | TTS | - |
| `QWEN_VOICE_ID` | TTS voice; read from the variable named by `tts.voice_env` when `tts.voice` is empty | - |
| `CARTESIA_API_KEY` | Cartesia STT/TTS credential; selected by `asr.api_key_env` and `tts.api_key_env` in the full Cartesia sample | - |
| `CARTESIA_VOICE_ID` | Approved Cartesia voice; selected by `tts.voice_env` when `tts.voice` is empty | - |
| `OPENAI_API_KEY` | Task/Interaction LLM | - |
| `VOICE_WEB_DIR` | Override the browser example's client directory | `examples/browser/web` |
| `VOICE_KOREAN_FIXTURE` | Korean Together/Cartesia STT contracts only: consented 16 kHz mono PCM16 WAV; the Cartesia contract sends a fixture of at most 15 seconds twice. English contracts generate their own WAV; the server does not read this variable | - |

All keys remain in the Rust gateway and are not sent to the browser.

## Observability

- **JSONL event log**: `target/voice-traces/<date>/<session_id>/events.jsonl`
  - Records partial revisions, commits, tool lifecycle events, TTS chunks, and playback ACKs on a best-effort basis. The bounded trace channel can drop events when full, so a missing log entry is not proof that an event never happened.
  - By default, redacts transcript text, agent replies, and tool results (which can carry customer data such as a reservation name), retaining only character counts. Tool names and success flags are kept; tool arguments are never logged.
  - Stores original text, tool results, and SessionClosed text only when `include_sensitive_payloads: true`.
  - Error messages (`agent_failed`, `provider_error`, and the matching `tracing` warnings) are logged as produced, because they are needed for operation. Tools and providers should not put customer data in error text.
  - The writer drains successfully queued events until the channel closes, including SessionClosed if admitted; this is not a complete audit trail.
- **Metrics**: a `VoiceRuntime` instance shares one registry of `voice_*` counters and latency series (P50/P95/P99) across its sessions. Hosts can inspect `runtime.metrics().snapshot()` and provide their own logging or exporter. The browser example does not automatically write snapshots to JSONL or expose a metrics endpoint; directly composed sessions can use a separately injected registry.
- When the browser WebSocket disconnects, the session supervisor is canceled and all tasks and TTS are cleaned up.
- When the ASR socket disconnects, a `provider_error` and internal `asr_stream_reset` are logged and reconnection uses exponential backoff from 250 ms to 8 s. Reconnect is fresh: pending PCM is discarded and audio during the disconnected interval may be lost; no lossless replay is claimed. Authentication/config rejections stop the recognizer without infinite retries, while enabled text injection remains usable.
- ASR input saturation reports `voice_asr_input_overflow_total`; client or supervisor output saturation terminates the session rather than blocking VAD/control processing indefinitely. Built-in client output waits at most one second; external hosts still own the capacity and consumption of their channels.
- A failed TTS reply discards its queued clauses; partial playback is aborted and conservatively settled before an independent act may replace the ledger. Every supervisor exit performs owned worker cleanup and main-turn resolution.

## Multiple sessions

Task, speculative, and deep agents use separate per-session `RuntimeAgent` instances when enabled; an explicit legacy interaction brain can also wrap its own agent. The configured semantic interpreter instead makes direct LLM-provider calls without conversation memory. Conversation memory does not mix across clients, and root turns do not block each other, but session creation includes agent/provider setup. Host tool objects and their backend are shared across sessions; in the browser example that backend is the reservation store. Metrics are also shared within each `VoiceRuntime` instance.

## What to watch in production event logs

The counter names below refer to host-exported metrics snapshots, not automatic JSONL log records. Correlate them with the best-effort event trace and diagnostic logs.

```text
voice_user_turn_committed_total     Frequency of valid commits
voice_claim_rejected_total          Rejected reply/claim admissions; does not count unchecked outcome-free claims
voice_task_stale_result_dropped_total  Results dropped after correction (intentional)
voice_self_echo_suppressed_total    Self-echo defenses triggered
voice_tts_failed_total               TTS failures (should be 0; the queue recovers automatically)
voice_speech_aborted_total           Intentional aborts
voice_abort_deferred_total           Aborts deferred by Interruptibility::Never
voice_playback_ack_timeout_total     Missing playback ACKs (indicates client connection quality)
voice_backchannel_emitted_total      Proactive backchannels spoken
voice_deep_work_started_total        Host-initiated deep-work requests
voice_turn_resolved_total            Turns settled in memory using the heard result
voice_turn_heard_partially_total     Audible resolutions whose heard text differs from the original agent Final
voice_turn_discarded_total           Turns rolled back from memory (stale, failed, or superseded)
voice_task_superseded_total          Turns canceled when the next turn commits during inference
voice_conversation_overflow_total    Committed requests rejected at the configured role backlog limit
voice_work_delivery_attempt_total    Deferred results released to the checked speech path
voice_work_delivery_invalidated_total Deferred results discarded at release after invalidation or expiry
voice_semantic_timeout_total         Semantic interpretation requests that missed agents.interaction.timeout_ms
```

`voice_turn_heard_partially_total` compares rendered heard text with the exact original Final. Fully played JSON replies, and even plain-text whitespace normalization, can increment it. It is not a standalone partial-playback or interruption-rate metric.

Watch logs for `semantic interpretation unavailable` or `timed out` (turns fall back to neutral timing), `reply not found in memory` (memory retains the generated reply) and `previous turn was never resolved` (missing resolution, a bug signal; recovery occurs after 10 seconds).

There is no built-in false-interruption metric. Use scenario expectations and inspect live speech-abort events alongside committed user turns; their ratio alone cannot distinguish intentional interruptions from incorrect classification.
