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
        let result = self.apply_proposal(id, &original).await;
        let reviewed = match result {
            Ok(Some(reply)) => Some(self.review_reply(id, &reply, &[])),
            Ok(None) => None,
            Err(error) => {
                self.note_failure(id);
                Some(Err(error))
            }
        };
        let m = self.managed.as_mut().unwrap();
        if reviewed.as_ref().is_some_and(Result::is_ok) && m.repeat == Some(id) {
            m.discard_pending();
            m.accept_result(id, true);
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
        match reviewed {
            Some(Ok(rendered)) => {
                self.queue_reviewed(id, original, Ok(rendered)).await?;
            }
            Some(Err(_)) => {
                m.settle_delivery(id, false, self.clock.now_us());
                self.metrics.inc("voice_claim_rejected_total");
                self.speak_failure_text().await?;
            }
            None => m.policy.settled(id, false),
        }
        self.start_next_conversation();
        Ok(())
    }

    async fn apply_proposal(&mut self, id: TaskId, original: &str) -> Result<Option<String>> {
        ensure!(original.len() <= 16_384, "oversized proposal");
        let p: Proposal = serde_json::from_str(original)?;
        let a = p.assessment;
        ensure!(a.valid() && a.complete != Some(false), "invalid assessment");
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
        if preference != SpeechPreference::Unchanged {
            m.preference = preference;
        }
        let d = m.dialogue.as_mut().unwrap();
        if matches!(intent, "switch" | "keep") {
            let c = d
                .choice
                .take()
                .ok_or_else(|| anyhow::anyhow!("missing priority question"))?;
            ensure!(
                decision.action == Wait
                    && input.priority == Some(c.prompt)
                    && c.heard
                    && c.deadline > now
                    && Some(c.version) == source.version
                    && !a.negated
                    && updates.is_empty(),
                "stale priority choice"
            );
            if intent == "switch" {
                ensure!(
                    m.policy
                        .reconcile()
                        .is_none_or(|op| op.effect != Effect::Unknown),
                    "effect unresolved"
                );
                input = c.input;
                updates = c.updates;
                decision.action = Delegate;
            }
        } else if decision.action == AskPriority {
            ensure!(
                p.reply.is_some()
                    && source.version.is_some()
                    && d.choice.as_ref().is_none_or(|c| c.deadline <= now),
                "priority question required or already pending"
            );
            m.policy.mark_priority(id);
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
            return Ok(p.reply.map(|r| r.to_string()));
        } else if !matches!(decision.action, Conversation | Wait) {
            d.choice = None;
        }

        if matches!(
            decision.action,
            Conversation | Clarify | Repeat(_) | CancelCommitted
        ) {
            ensure!(
                p.reply.is_some() || preference == SpeechPreference::Silent || m.silent(),
                "missing reply"
            );
        }
        if matches!(decision.action, Delegate | Revise(_)) {
            // Stage replacements before modifying the old request. Missing fields must not retire valid work.
            let mut staged = if decision.action == Delegate {
                SemanticFrame::default()
            } else {
                self.state.semantic_frame.clone()
            };
            for update in &updates {
                staged.set_slot(update.clone());
            }
            staged.commit_pending();
            ensure!(
                staged.slots.len() <= 128 && serde_json::to_vec(&staged)?.len() <= 16_384,
                "work frame exceeds budget"
            );
            if m.policy.host.conditions(&staged).is_none() {
                ensure!(p.reply.is_some(), "incomplete request needs clarification");
                m.work.held = m.work.version.is_some();
                m.release_candidate();
                return Ok(p.reply.map(|r| r.to_string()));
            }
            if decision.action == Delegate {
                self.state.semantic_frame = SemanticFrame::default();
            }
            self.apply_slot_updates(updates, None).await?;
            self.state.semantic_frame.commit_pending();
        } else {
            ensure!(updates.is_empty(), "updates require a work action");
        }
        let frame = self.state.semantic_frame.clone();
        let m = self.managed.as_mut().unwrap();
        let terms = m.policy.host.conditions(&frame);
        let unknown = m
            .policy
            .reconcile()
            .is_some_and(|op| op.effect == Effect::Unknown);
        let next = m.work.transition(decision.action, terms, now, unknown);
        if matches!(next.action, Clarify) && p.reply.is_none() {
            anyhow::bail!("clarification required");
        }
        if matches!(next.action, Repeat(_)) {
            m.repeat = Some(id);
        }
        m.release_candidate();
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
        Ok(p.reply.map(|r| r.to_string()))
    }
}
