//! Optional, session-local host checks for bound task tools and spoken results.

use super::render::{InvocationProof, RenderedReply, SpeechRenderer};
use crate::agent::AgentTurnRequest;
use crate::ids::TaskId;
use crate::semantics::SemanticFrame;

/// One confirmed observation, scoped to its original session and execution.
pub struct RetainedEvidence {
    pub task_id: TaskId,
    pub thought_epoch: u64,
    pub proof: InvocationProof,
    pub expires_at_us: u64,
}

/// Immutable input to a trusted host review. The previous record is never mixed into current proofs.
pub struct ReplyEvidence<'a> {
    pub task_id: TaskId,
    pub proposal: &'a str,
    pub current: &'a [InvocationProof],
    /// A previously validated observation and its original session-clock deadline.
    pub previous: Option<&'a RetainedEvidence>,
    pub frame: &'a SemanticFrame,
    pub renderer: &'a dyn SpeechRenderer,
}

/// Source selected by trusted code, never a record ID claimed by the model.
#[derive(Debug, PartialEq, Eq)]
pub enum ReplySource {
    Current,
    Previous,
    /// A factual restatement, never a transaction or a tool receipt.
    CommittedSlot(String),
}

/// A host-approved expression, not permission to bypass the runtime claim gate.
pub struct ReviewedReply {
    pub reply: RenderedReply,
    /// Absolute deadline on the session clock. Reusing a record cannot extend its lifetime.
    pub expires_at_us: u64,
    pub source: ReplySource,
}

/// One instance per session. Callbacks must be bounded, synchronous and free of external I/O.
/// The host is responsible for validating meaning, permission and atomic deduplication at the backend.
pub trait SessionPolicy: Send + Sync {
    /// Called on admitted speech input, including before commit. Only typed Finals carry text here.
    fn input(&self, injected: Option<&str>);
    /// Invalidate outstanding permission and queued results on a dependency change or session shutdown.
    fn invalidate(&self);
    /// Bind the committed input to the actual main execution, not a model-supplied identifier.
    fn begin(&self, request: &AgentTurnRequest, frame: &SemanticFrame);
    /// Check every bound task tool immediately before dispatch. Unknown operations should fail closed.
    /// The opaque sender is an execution correlation token, not user authentication.
    fn allow_tool(
        &self,
        task: TaskId,
        sender: &str,
        operation: &str,
        args: &serde_json::Value,
    ) -> bool;
    /// Validate the proposed meaning or return a separately constructed, trusted expression.
    fn review(&self, evidence: ReplyEvidence<'_>) -> anyhow::Result<ReviewedReply>;
    /// Recheck host validity at queue entry and again before TTS admission.
    fn current(&self, task: TaskId) -> bool;
    /// Full delivery requires all authorized clauses, not just the last playback acknowledgement.
    fn settled(&self, task: TaskId, fully_played: bool);
}
