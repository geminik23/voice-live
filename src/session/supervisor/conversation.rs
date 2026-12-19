//! Configured dialogue uses the same logical work and execution owners as direct sessions.
use super::*;
use anyhow::ensure;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum WorkStatus {
    Started,
    Progress,
    NeedsInput,
    Completed,
    Failed,
    EffectUnknown,
}

// The source execution and phase sequence identify an event. Only admitted worker events advance it.
#[derive(Serialize)]
pub(super) struct WorkUpdate {
    work: (uuid::Uuid, u64),
    task: TaskId,
    epoch: u64,
    sequence: u8,
    status: WorkStatus,
    deadline: Option<u64>,
    evidence: Vec<String>,
}

impl WorkUpdate {
    pub(super) fn valid(&self, now: u64) -> bool {
        self.deadline.is_none_or(|deadline| now < deadline)
    }

    pub(super) fn new(e: Execution) -> Self {
        let v = e.version.expect("work version");
        Self {
            work: (v.id, v.revision),
            task: e.task,
            epoch: e.epoch,
            sequence: 1,
            status: WorkStatus::Started,
            deadline: None,
            evidence: vec![],
        }
    }
}

#[derive(Clone)]
struct Input {
    turn: TurnId,
    text: String,
    revision: Revision,
    question: Option<Question>,
    priority: Option<TaskId>,
}

struct Choice {
    input: Input,
    updates: Vec<SlotUpdate>,
    version: WorkVersion,
    prompt: TaskId,
    deadline: u64,
    heard: bool,
}

#[derive(Default)]
pub(super) struct Dialogue {
    active: Option<Input>,
    waiting: VecDeque<Input>,
    choice: Option<Choice>,
}

impl Dialogue {
    pub(super) fn busy(&self) -> bool {
        self.active.is_some() || !self.waiting.is_empty()
    }
    pub(super) fn settle_choice(&mut self, id: TaskId, full: bool, now: u64) {
        if let Some(choice) = &mut self.choice
            && choice.prompt == id
        {
            choice.heard = full && choice.deadline > now;
            if !choice.heard {
                self.choice = None;
            }
        }
    }

    pub(super) fn priority_request(&self, now: u64) -> Option<&str> {
        self.choice
            .as_ref()
            .filter(|c| c.heard && c.deadline > now)
            .map(|c| c.input.text.as_str())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Proposal {
    assessment: SemanticAssessment,
    #[serde(default)]
    speech: SpeechPreference,
    revision: Option<u64>,
    question: Option<SpeechId>,
    reply: Option<Value>,
}

impl Proposal {
    fn parse(original: &str) -> Result<Self> {
        ensure!(original.len() <= 16_384, "oversized proposal");
        let proposal: Self = serde_json::from_str(original)?;
        ensure!(
            proposal.assessment.valid() && proposal.assessment.complete != Some(false),
            "invalid assessment"
        );
        Ok(proposal)
    }

    // Rejecting a side answer or priority choice does not introduce a pending correction.
    fn unrelated_to_conditions(&self) -> bool {
        self.assessment.updates.is_empty()
            && self.assessment.state == UserSpeechState::Complete
            && matches!(
                self.assessment.intent.as_deref(),
                Some("keep" | "switch" | "conversation" | "repeat" | "wait")
            )
    }
}

impl Managed {
    pub(in crate::session::supervisor) fn note_progress(&mut self, id: TaskId) {
        if let Some(u) = &mut self.work.update
            && u.task == id
            && u.sequence == 1
        {
            u.sequence = 2;
            u.status = WorkStatus::Progress;
        }
    }

    pub(in crate::session::supervisor) fn note_terminal(
        &mut self,
        id: TaskId,
        result: Option<&(RenderedReply, Option<u64>)>,
    ) {
        if self.work.running == Some(id) && self.work.update.is_none() {
            // Admission can fail without an AgentStarted event.
            self.work.update = Some(WorkUpdate::new(self.attempts[&id].execution));
        }
        if let Some(u) = &mut self.work.update
            && u.task == id
            && u.sequence < 3
        {
            u.sequence = 3;
            if let Some((reply, deadline)) = result {
                u.status = if reply.question.is_some() {
                    WorkStatus::NeedsInput
                } else {
                    WorkStatus::Completed
                };
                u.deadline = *deadline;
                u.evidence.clone_from(&reply.records);
            } else {
                u.status = if self
                    .policy
                    .reconcile()
                    .is_some_and(|op| op.task == id && op.effect == Effect::Unknown)
                {
                    WorkStatus::EffectUnknown
                } else {
                    WorkStatus::Failed
                };
            }
        }
    }
}

impl VoiceSession {
    pub(in crate::session::supervisor) fn is_conversation_proposal(&self, id: TaskId) -> bool {
        self.managed
            .as_ref()
            .is_some_and(|m| m.dialogue.is_some() && m.foreground == Some(id))
    }

    pub(in crate::session::supervisor) fn note_failure(&mut self, id: TaskId) {
        if let Some(m) = &mut self.managed {
            m.note_terminal(id, None);
            if m.foreground == Some(id)
                && let Some(d) = &mut m.dialogue
            {
                d.active = None;
                m.work.held = m.work.version.is_some();
                m.release_candidate();
            }
        }
    }

    pub(in crate::session::supervisor) async fn admit_conversation(
        &mut self,
        turn: TurnId,
        text: String,
        revision: Revision,
    ) -> Result<()> {
        if self.state.active_speech_id.is_some() && !self.current_act_is_never_protected() {
            self.abort_current_speech(InterruptionReason::UserTurn)
                .await?;
            self.settle_all_stopping_now();
            self.resolve_settled_turns();
        }
        let m = self.managed.as_mut().unwrap();
        let d = m.dialogue.as_mut().unwrap();
        if d.waiting.len() >= 8 {
            self.metrics.inc("voice_conversation_overflow_total");
            m.work.held = true;
            m.policy.hold(true, m.silent());
            return self.speak_failure_text().await;
        }
        d.waiting.push_back(Input {
            turn,
            text,
            revision,
            question: m.work.question,
            priority: d.choice.as_ref().filter(|c| c.heard).map(|c| c.prompt),
        });
        self.start_next_conversation();
        Ok(())
    }

    pub(super) fn start_next_conversation(&mut self) {
        if self.current_act_is_never_protected() {
            return;
        }
        let m = self.managed.as_mut().unwrap();
        let Some(d) = &mut m.dialogue else { return };
        if d.active.is_some() || m.foreground.is_some() {
            return;
        }
        if let Some(input) = d.waiting.pop_front() {
            let request = (input.turn, input.text.clone(), input.revision);
            d.active = Some(input);
            let frame = self.state.semantic_frame.clone();
            self.start_execution(
                request,
                &frame,
                Role::Conversation,
                None,
                WorkAction::Conversation,
            );
        }
    }

    pub(in crate::session::supervisor) async fn on_conversation_proposal(
        &mut self,
        id: TaskId,
        original: String,
    ) -> Result<()> {
        let proposal = Proposal::parse(&original);
        let preserve_scope = proposal.as_ref().is_ok_and(|p| p.unrelated_to_conditions());
        let result = match proposal {
            Ok(p) => self.apply_proposal(id, p).await,
            Err(error) => Err(error),
        };
        let m = self.managed.as_mut().unwrap();
        if result.is_err() {
            m.dialogue.as_mut().unwrap().active = None;
            if !preserve_scope && m.work.version.is_some() {
                m.work.held = true;
            }
            m.release_candidate();
        }
        m.finish(id, Some(original.clone()));
        self.active_tasks.remove(&id);
        self.state.evidence.remove(&format!("agent_final:{id}"));
        if self.state.local_vad_active
            || !self.turn_buffer.is_empty()
            || !self.transcript.current_text().is_empty()
        {
            m.policy.hold(true, m.silent());
        }
        match result {
            Ok(Some(rendered)) => {
                self.queue_reviewed(id, original, Ok(rendered)).await?;
            }
            Err(_) => {
                m.settle_delivery(id, false, self.clock.now_us());
                self.metrics.inc("voice_claim_rejected_total");
                self.speak_failure_text().await?;
            }
            Ok(None) => m.policy.settled(id, false),
        }
        self.start_next_conversation();
        Ok(())
    }

    async fn apply_proposal(
        &mut self,
        id: TaskId,
        p: Proposal,
    ) -> Result<Option<(RenderedReply, Option<u64>)>> {
        let a = p.assessment;
        let now = self.clock.now_us();
        let m = self.managed.as_mut().unwrap();
        let mut input = m
            .dialogue
            .as_mut()
            .unwrap()
            .active
            .take()
            .expect("admitted proposal");
        let source = m.attempts[&id].execution;
        ensure!(
            source.turn == input.turn && source.version == m.work.version,
            "stale conversation"
        );
        let intent = a.intent.as_deref().unwrap_or("clarify");
        if p.revision.is_some()
            || matches!(
                intent,
                "revise" | "answer" | "cancel" | "repeat" | "withdraw" | "switch" | "keep"
            )
        {
            ensure!(
                p.revision.is_some() && p.revision == source.version.map(|v| v.revision),
                "stale work"
            );
        }
        let mut updates: Vec<_> = a
            .updates
            .iter()
            .map(|u| SlotUpdate {
                slot: u.slot.clone(),
                operation: u.operation,
                old_value: u.old_value.clone(),
                new_value: u.new_value.clone(),
                confidence: u.confidence,
                source_revision: input.revision,
            })
            .collect();
        let mut decision = m.decide(
            !updates.is_empty(),
            Some(&a),
            &self.state.semantic_frame,
            now,
        );
        use WorkAction::*;
        if a.negated && matches!(decision.action, Delegate | Answer(_) | AskPriority) {
            anyhow::bail!("negated request");
        }
        if let Answer(q) = decision.action {
            ensure!(
                Some(q) == input.question
                    && Some(q.id) == p.question
                    && self
                        .state
                        .committed_user_turns
                        .last()
                        .is_some_and(|t| t.turn_id == input.turn)
                    && !self.state.local_vad_active
                    && self.turn_buffer.is_empty()
                    && self.transcript.current_text().is_empty(),
                "ambiguous answer"
            );
        } else {
            ensure!(p.question.is_none(), "unexpected question");
        }
        if decision.speech != SpeechPreference::Unchanged && p.speech != SpeechPreference::Unchanged
        {
            ensure!(decision.speech == p.speech, "speech policy conflict");
        }
        let preference = if decision.speech == SpeechPreference::Unchanged {
            p.speech
        } else {
            decision.speech
        };
        let d = m.dialogue.as_ref().unwrap();
        let selection = matches!(decision.action, KeepCurrent | SwitchToPending);
        if selection {
            let c = d
                .choice
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing priority question"))?;
            ensure!(
                input.priority == Some(c.prompt)
                    && c.heard
                    && c.deadline > now
                    && Some(c.version) == source.version
                    && !a.negated
                    && updates.is_empty(),
                "stale priority choice"
            );
            if decision.action == SwitchToPending {
                ensure!(
                    m.policy
                        .reconcile()
                        .is_none_or(|op| op.effect != Effect::Unknown),
                    "effect unresolved"
                );
                input = c.input.clone();
                updates = c.updates.clone();
                decision.action = Delegate;
            } else {
                decision.action = Wait;
            }
        } else if decision.action == AskPriority {
            ensure!(
                p.reply.is_some()
                    && source.version.is_some()
                    && d.choice.as_ref().is_none_or(|c| c.deadline <= now),
                "priority question required or already pending"
            );
        }

        let change = matches!(decision.action, Delegate | Revise(_));
        ensure!(
            change || decision.action == AskPriority || updates.is_empty(),
            "updates require a work action"
        );
        let mut frame = if decision.action == Delegate {
            SemanticFrame::default()
        } else {
            self.state.semantic_frame.clone()
        };
        if change {
            for update in &updates {
                frame.set_slot(update.clone());
            }
            frame.commit_pending();
            ensure!(
                frame.slots.len() <= 128 && serde_json::to_vec(&frame)?.len() <= 16_384,
                "work frame exceeds budget"
            );
        }
        let terms = m.policy.host.conditions(&frame);
        let incomplete = change && terms.is_none();
        let unknown = m
            .policy
            .reconcile()
            .is_some_and(|op| op.effect == Effect::Unknown);
        if let Answer(_) = decision.action {
            ensure!(
                !unknown && terms == m.work.conditions,
                "answer conditions changed"
            );
        }
        if incomplete || matches!(decision.action, Clarify | CancelCommitted | Repeat(_)) {
            ensure!(
                p.reply.is_some(),
                "clarification or replay requires a reply"
            );
        } else if decision.action == Conversation {
            ensure!(
                p.reply.is_some() || preference == SpeechPreference::Silent || m.silent(),
                "missing reply"
            );
        }
        // These flags are scoped to this attempt and are retired even on review failure.
        if decision.action == AskPriority {
            m.policy.mark_priority(id);
        }
        if matches!(decision.action, Repeat(_)) {
            m.repeat = Some(id);
        }
        let review_frame = (change && !incomplete).then_some(&frame);
        let reviewed = p
            .reply
            .map(|r| self.review_reply(id, &r.to_string(), &[], review_frame))
            .transpose()?;

        // Commit only after validating both the action and its optional spoken expression.
        let m = self.managed.as_mut().unwrap();
        if preference != SpeechPreference::Unchanged {
            m.preference = preference;
        }
        if incomplete {
            m.work.held = m.work.version.is_some();
            m.release_candidate();
            return Ok(reviewed);
        }
        let d = m.dialogue.as_mut().unwrap();
        if decision.action == AskPriority {
            d.choice = Some(Choice {
                input,
                updates,
                version: source.version.unwrap(),
                prompt: id,
                deadline: now.saturating_add(60_000_000),
                heard: false,
            });
            m.work.suspended = m.work.question.take().or(m.work.suspended);
            m.release_candidate();
            return Ok(reviewed);
        }
        if selection || !matches!(decision.action, Conversation | Wait) {
            d.choice = None;
        }
        if change {
            if decision.action == Delegate {
                self.state.semantic_frame = SemanticFrame::default();
            }
            self.apply_slot_updates(updates, None).await?;
            self.state.semantic_frame.commit_pending();
        }
        let m = self.managed.as_mut().unwrap();
        let next = m.work.transition(decision.action, terms, now, unknown);
        m.release_candidate();
        if matches!(next.action, Repeat(_)) {
            // An undelivered original already owns the next eligible attempt, including during silence.
            if m.pending_result.is_some() {
                return Ok(None);
            }
            m.accept_result(id, true);
        }
        if let Some(retired) = next.retire {
            self.retire_execution(retired);
        }
        if next.clear {
            self.clear_work_result();
        }
        if next.role == Some(Role::Work) {
            self.start_execution(
                (input.turn, input.text, input.revision),
                &frame,
                Role::Work,
                next.answer,
                next.action,
            );
        } else if matches!(next.action, Cancel(_)) {
            self.state.active_task_id = None;
            self.state.task = TaskState::Cancelled;
        }
        Ok(reviewed)
    }
}
