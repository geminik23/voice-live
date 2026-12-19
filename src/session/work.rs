//! Opt-in, single-work sessions. Host callbacks are synchronous, bounded and local.
//! The host must check scope, expiry and deduplication again at the actual effect.

use crate::agent::{AgentTurnRequest, CognitiveAgent};
use crate::config::ToolEffect;
use crate::ids::{SessionId, SpeechId, TaskId, TurnId};
use crate::interaction::{ExpectedAnswerType, SemanticAssessment};
use crate::semantics::SemanticFrame;
use crate::speech::policy::{ReplyEvidence, ReviewedReply, SessionPolicy};
use parking_lot::Mutex;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use uuid::Uuid;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WorkVersion {
    pub id: Uuid,
    pub revision: u64,
}

/// Normalized by the host, including relevant absent filters and defaults.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Conditions {
    pub lookup: Value,
    pub approval: Value,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Question {
    pub id: SpeechId,
    pub work: WorkVersion,
    pub expected: ExpectedAnswerType,
    pub expires_at_us: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WorkAction {
    Conversation,
    Delegate,
    AskPriority,
    /// Resolve a played priority prompt without replacing the current work.
    KeepCurrent,
    /// Select the held request only after the supervisor validates the prompt.
    SwitchToPending,
    Revise(WorkVersion),
    Withdraw(WorkVersion),
    Cancel(WorkVersion),
    /// A request for a separate compensating operation, not permission to run it.
    CancelCommitted,
    Answer(Question),
    Repeat(WorkVersion),
    Clarify,
    Wait,
}

/// Speech control is independent of the committed action and of an immediate semantic stop.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeechPreference {
    #[default]
    Unchanged,
    ResultsOnly,
    Silent,
    Resume,
}

#[derive(Clone, Copy, Debug)]
pub struct Decision {
    pub action: WorkAction,
    pub speech: SpeechPreference,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Work,
    Conversation,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Effect {
    Unknown,
    Confirmed,
    Rejected,
}

#[derive(Clone, Copy, Debug)]
pub struct Operation {
    pub id: Uuid,
    pub work: WorkVersion,
    pub task: TaskId,
    pub effect: Effect,
}

#[derive(Clone, Copy, Debug)]
pub struct Execution {
    pub role: Role,
    pub turn: TurnId,
    pub version: Option<WorkVersion>,
    pub task: TaskId,
    pub epoch: u64,
    pub answer: Option<Question>,
    /// Ask for priority instead of silently accepting another independent request.
    pub ask_priority: bool,
}

/// Values are supplied by the session, not by model-selected IDs.
pub struct WorkInput<'a> {
    pub assessment: &'a SemanticAssessment,
    pub work: Option<WorkVersion>,
    pub question: Option<Question>,
    pub frame: &'a SemanticFrame,
}

impl WorkInput<'_> {
    /// Map a structured intent to the session snapshot. The host can restrict it further.
    pub fn proposed_action(&self) -> WorkAction {
        use WorkAction::*;
        match self.assessment.intent.as_deref() {
            Some("conversation") => Conversation,
            Some("delegate") => Delegate,
            Some("revise") => self.work.map_or(Clarify, Revise),
            Some("withdraw") => self.work.map_or(Clarify, Withdraw),
            Some("cancel") => self.work.map_or(Clarify, Cancel),
            Some("cancel_committed") => CancelCommitted,
            Some("answer") => self.question.map_or(Clarify, Answer),
            Some("repeat") => self.work.map_or(Clarify, Repeat),
            Some("keep") => KeepCurrent,
            Some("switch") => SwitchToPending,
            Some("wait") => Wait,
            _ => Clarify,
        }
    }
}

/// A trusted, per-session host. No callback may perform network I/O.
pub trait WorkHost: Send + Sync {
    fn decide(&self, input: WorkInput<'_>) -> Decision;
    fn conditions(&self, frame: &SemanticFrame) -> Option<Conditions>;
    fn review(
        &self,
        execution: Execution,
        evidence: ReplyEvidence<'_>,
    ) -> anyhow::Result<ReviewedReply>;
    /// Revalidate host facts at queue and synthesis admission, independently of tool permission.
    fn current(&self, execution: Execution) -> bool;
    /// Supply only bounded, verified facts, not raw executor or assistant output.
    fn facts(&self, _version: WorkVersion) -> Option<Value> {
        None
    }
    fn begin(&self, _execution: Execution, _request: &AgentTurnRequest, _frame: &SemanticFrame) {}
    fn input(&self, _injected: Option<&str>) {}
    fn revoke(&self, _task: TaskId) {}
    fn delivered(&self, _execution: Execution, _full: bool) {}
    /// None denies execution. For writes return a host-owned operation key and bind it to the exact arguments.
    fn authorize(
        &self,
        _execution: Execution,
        _sender: &str,
        _tool: &str,
        _args: &Value,
    ) -> Option<Uuid> {
        None
    }
    /// Read the original operation's local receipt, never issue a replacement write.
    fn effect(&self, _operation: Uuid) -> Effect {
        Effect::Unknown
    }
}

/// Implementations must register atomically with a successful start and be cancellation safe before registration.
#[async_trait::async_trait]
pub trait WorkAgent: CognitiveAgent {
    /// Reject unsupported role, tool binding or memory ownership before the session starts.
    fn check_binding(&self, role: Role, policy: &Arc<WorkPolicy>) -> anyhow::Result<()>;
    /// Called once after stream drop. Success means the execution context is safe to reuse, not that the reply was heard.
    async fn settle_execution(&self, task: TaskId, original: Option<&str>) -> anyhow::Result<()>;
}

#[derive(Default)]
struct Admission {
    session: Option<SessionId>,
    clock: Option<crate::clock::ClockRef>,
    executions: HashMap<TaskId, Execution>,
    running: Option<TaskId>,
    writes: Option<TaskId>,
    operation: Option<Operation>,
    held: bool,
    silent: bool,
    reads: Vec<String>,
    tools: Vec<String>,
}

/// Shared only by the session supervisor and its bound tools. Construct a fresh instance per session.
pub struct WorkPolicy {
    pub(crate) host: Arc<dyn WorkHost>,
    state: Mutex<Admission>,
}

impl WorkPolicy {
    pub fn new(host: Arc<dyn WorkHost>) -> Arc<Self> {
        Arc::new(Self {
            host,
            state: Mutex::default(),
        })
    }

    pub(crate) fn bind(
        &self,
        id: SessionId,
        clock: crate::clock::ClockRef,
        config: &crate::VoiceRuntimeConfig,
    ) -> anyhow::Result<()> {
        let mut state = self.state.lock();
        anyhow::ensure!(state.session.is_none(), "work policy already used");
        state.session = Some(id);
        state.clock = Some(clock);
        for (tool, effect) in &config.tools.effects {
            state.tools.push(tool.clone());
            if *effect == ToolEffect::PureRead {
                state.reads.push(tool.clone());
            }
        }
        Ok(())
    }

    pub(crate) fn register(&self, execution: Execution) {
        let mut state = self.state.lock();
        if execution.role == Role::Work {
            state.running = Some(execution.task);
            state.writes = execution.answer.map(|_| execution.task);
        }
        state.executions.insert(execution.task, execution);
    }

    pub(crate) fn mark_priority(&self, task: TaskId) {
        if let Some(execution) = self.state.lock().executions.get_mut(&task) {
            execution.ask_priority = true;
        }
    }

    pub(crate) fn close(&self, id: TaskId) {
        let mut state = self.state.lock();
        if state.running == Some(id) {
            state.running = None;
            state.writes = None;
            self.host.revoke(id);
        }
    }

    pub(crate) fn held(&self) -> bool {
        self.state.lock().held
    }

    fn revoke_write(&self, state: &mut Admission) {
        state.writes = None;
        if let Some(id) = state.running
            && state
                .executions
                .get(&id)
                .is_some_and(|e| e.answer.is_some())
        {
            self.host.revoke(id);
        }
    }

    pub(crate) fn hold(&self, held: bool, silent: bool) {
        let mut state = self.state.lock();
        state.held = held;
        state.silent = silent;
        if held {
            self.revoke_write(&mut state);
        }
    }

    pub(crate) fn execution(&self, id: TaskId) -> Option<Execution> {
        self.state.lock().executions.get(&id).copied()
    }

    /// Confirmation updates only the original operation, never the current work or its delivery.
    pub fn reconcile(&self) -> Option<Operation> {
        let mut state = self.state.lock();
        let op = state.operation.as_mut()?;
        if op.effect == Effect::Unknown {
            op.effect = self.host.effect(op.id);
        }
        Some(*op)
    }
}

impl SessionPolicy for WorkPolicy {
    fn input(&self, injected: Option<&str>) {
        let mut state = self.state.lock();
        state.held = true;
        self.revoke_write(&mut state);
        self.host.input(injected);
    }
    fn invalidate(&self) {
        let mut state = self.state.lock();
        if let Some(id) = state.running.take() {
            self.host.revoke(id);
        }
        state.writes = None;
        state.executions.clear();
    }
    fn begin(&self, request: &AgentTurnRequest, frame: &SemanticFrame) {
        if let Some(execution) = self.execution(request.task_id) {
            self.host.begin(execution, request, frame);
        }
    }
    fn allow_tool(&self, task: TaskId, sender: &str, tool: &str, args: &Value) -> bool {
        let mut state = self.state.lock();
        if state.running != Some(task) || !state.tools.iter().any(|name| name == tool) {
            return false;
        }
        let execution = state.executions[&task];
        let read = state.reads.iter().any(|name| name == tool);
        if !read
            && (state.held
                || state.writes != Some(task)
                || execution.answer.is_none_or(|q| {
                    state
                        .clock
                        .as_ref()
                        .is_none_or(|clock| clock.now_us() >= q.expires_at_us)
                })
                || state
                    .operation
                    .is_some_and(|op| op.effect == Effect::Unknown))
        {
            return false;
        }
        let Some(id) = self.host.authorize(execution, sender, tool, args) else {
            return false;
        };
        if !read {
            state.writes = None;
            state.operation = Some(Operation {
                id,
                work: execution.version.expect("work execution"),
                task,
                effect: Effect::Unknown,
            });
        }
        true
    }
    fn review(&self, evidence: ReplyEvidence<'_>) -> anyhow::Result<ReviewedReply> {
        let execution = self
            .execution(evidence.task_id)
            .ok_or_else(|| anyhow::anyhow!("unknown execution"))?;
        anyhow::ensure!(self.host.current(execution), "host revoked result");
        self.host.review(execution, evidence)
    }
    fn current(&self, task: TaskId) -> bool {
        let state = self.state.lock();
        !state.silent
            && state.executions.get(&task).is_some_and(|e| {
                (!state.held || e.role == Role::Conversation) && self.host.current(*e)
            })
    }
    fn settled(&self, task: TaskId, full: bool) {
        let execution = self.state.lock().executions.remove(&task);
        if let Some(e) = execution {
            self.host.delivered(e, full);
        }
    }
}
