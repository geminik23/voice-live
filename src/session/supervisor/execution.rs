//! One owner per role, from worker admission through verified memory settlement.

use super::*;
use crate::session::task_runner::forward_stream;
use crate::session::work::WorkAgent;
use tokio::sync::{Mutex, oneshot};

pub(super) struct Lane {
    pub agent: Arc<dyn WorkAgent>,
    reusable: Arc<Mutex<bool>>,
}

impl Lane {
    pub fn new(agent: Arc<dyn WorkAgent>) -> Self {
        Self {
            agent,
            reusable: Arc::new(Mutex::new(true)),
        }
    }

    pub fn worker(&self, session: &VoiceSession) -> Worker {
        Worker {
            agent: self.agent.clone(),
            reusable: self.reusable.clone(),
            tx: session.event_tx.clone(),
            meta: session.meta_factory.clone(),
            metrics: session.metrics.clone(),
            timeout: Duration::from_millis(session.config.agents.task.timeout_ms),
        }
    }
}

pub(super) struct Worker {
    agent: Arc<dyn WorkAgent>,
    reusable: Arc<Mutex<bool>>,
    tx: mpsc::Sender<VoiceEvent>,
    meta: Arc<dyn MetaFactory>,
    metrics: MetricsRef,
    timeout: Duration,
}

// Aborting a worker during shutdown must not turn an uncertain context into a clean one.
struct Lease<'a> {
    reusable: &'a mut bool,
    metrics: &'a MetricsRef,
}
impl Drop for Lease<'_> {
    fn drop(&mut self) {
        self.metrics.inc(if *self.reusable {
            "voice_execution_settled_total"
        } else {
            "voice_execution_isolated_total"
        });
    }
}

impl Worker {
    pub async fn run(
        self,
        request: AgentTurnRequest,
        cancel: CancellationToken,
        decision: oneshot::Receiver<Option<String>>,
    ) {
        let id = request.task_id;
        let epoch = request.thought_epoch;
        let fail = |message: &str| VoiceEvent::AgentFailed {
            meta: self.meta.new_meta(),
            task_id: id,
            thought_epoch: epoch,
            message: message.into(),
        };
        let mut reusable = tokio::select! {
            biased;
            _ = cancel.cancelled() => return,
            guard = self.reusable.lock() => guard,
        };
        let deadline = tokio::time::Instant::now() + self.timeout;
        let start = async {
            anyhow::ensure!(*reusable, "execution context isolated");
            self.agent.start_turn(request).await
        };
        let stream = tokio::select! {
            biased;
            _ = cancel.cancelled() => return,
            result = tokio::time::timeout_at(deadline, start) => match result {
                Ok(Ok(stream)) => stream,
                _ => {
                    tokio::select! { _ = cancel.cancelled() => (), _ = self.tx.send(fail("execution admission failed")) => () }
                    return;
                }
            }
        };
        *reusable = false;
        let lease = Lease {
            reusable: &mut reusable,
            metrics: &self.metrics,
        };
        self.metrics.inc("voice_execution_registered_total");
        let forward = forward_stream(
            stream,
            id,
            epoch,
            cancel.clone(),
            self.tx.clone(),
            self.meta.clone(),
        );
        tokio::select! {
            biased;
            _ = cancel.cancelled() => (),
            result = tokio::time::timeout_at(deadline, forward) => if result.is_err() {
                tokio::select! { _ = cancel.cancelled() => (), _ = self.tx.send(fail("agent turn timed out")) => () }
            }
        }
        // Only the supervisor can release the result after checking and transferring its evidence.
        let Ok(resolution) = decision.await else {
            return;
        };
        self.metrics.inc("voice_execution_resolution_total");
        *lease.reusable = matches!(
            tokio::time::timeout(
                Duration::from_secs(10),
                self.agent.settle_execution(id, resolution.as_deref())
            )
            .await,
            Ok(Ok(()))
        );
    }
}
