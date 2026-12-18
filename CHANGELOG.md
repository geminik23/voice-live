# Changelog

## Unreleased

### Added

- Direct hosts can opt into `VoiceSessionBuilder::for_work` to preserve one versioned request across side questions, revise its dependencies and reconcile an uncertain write by its original operation key.
- Work sessions settle each role independently of playback and isolate unsafe execution memory. Existing single-main builders and example configurations are unchanged.

- Hosts can install a per-session `SessionPolicy` through `RuntimePolicies::with_session_policy` to review task replies and authorize bound task tools before execution. Without a policy, the existing renderer contract still applies.
- A policy can use a committed slot or revalidate one retained execution record for a new reply without invoking the tool again. Reuse cannot extend the record's expiry.

### Changed

- Speech validity and expiry are rechecked before synthesis, including after a slow cache lookup or provider connection.

### Fixed

- Corrected slots become `Committed` at the user turn boundary. Pending corrections cannot serve as committed speech evidence.

### Browser example

- The demo now builds booking statements from verified results and accepts a bounded set of conversational expressions. To approve a reservation, wait for the entire prompt and type `BOOK` followed by a space and the six announced digits. A spoken yes or a model-supplied confirmation flag cannot authorize a write. See [demo booking approval](docs/deployment.md#demo-booking-approval).

## [0.1.0](https://crates.io/crates/voice-live/0.1.0) - 2026-11-08

- Initial release of the full-duplex voice runtime with streaming speech providers, interruption handling, playback-based conversation memory and optional `ai-agents` integration.
