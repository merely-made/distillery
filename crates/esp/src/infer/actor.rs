use std::collections::{HashSet, VecDeque};
use std::ops::ControlFlow;
use std::sync::mpsc::Receiver;

use armillary::actor::spawn_named;
use armillary::{ActorHandle, Wake};

use crate::infer::provider::{
    GenerationCheckpoint, GenerationRequest, InferError, InferenceProvider, ModelCapability,
};

#[derive(Debug, Clone, PartialEq)]
pub enum InferCommand {
    Generate { id: u64, request: GenerationRequest },
    Cancel { id: u64 },
    Checkpointed {
        id: u64,
        request: GenerationRequest,
        resume: Option<GenerationCheckpoint>,
    },
    Pause { id: u64 },
}

#[derive(Debug, Clone, PartialEq)]
pub enum InferUpdate {
    Ready { capability: ModelCapability },
    Session {
        identity: super::provider::SessionIdentity,
    },
    LoadFailed { error: InferError },
    Started { id: u64 },
    Fragment { id: u64, text: String },
    Checkpoint {
        id: u64,
        checkpoint: GenerationCheckpoint,
    },
    Paused { id: u64 },
    Finished { id: u64, text: String },
    Cancelled { id: u64 },
    Failed { id: u64, error: InferError },
}

pub fn spawn_inference_actor<F>(
    wake: Wake,
    build: F,
) -> (ActorHandle<InferCommand>, Receiver<InferUpdate>)
where
    F: FnOnce() -> Box<dyn InferenceProvider> + Send + 'static,
{
    spawn_inference_actor_fallible(wake, move || Ok(build()))
}

pub fn spawn_inference_actor_fallible<F>(
    wake: Wake,
    build: F,
) -> (ActorHandle<InferCommand>, Receiver<InferUpdate>)
where
    F: FnOnce() -> Result<Box<dyn InferenceProvider>, InferError> + Send + 'static,
{
    spawn_inference_actor_with_checkpoints(wake, build, |_, _| Ok(()))
}

pub fn spawn_inference_actor_with_checkpoints<F, C>(
    wake: Wake,
    build: F,
    mut commit: C,
) -> (ActorHandle<InferCommand>, Receiver<InferUpdate>)
where
    F: FnOnce() -> Result<Box<dyn InferenceProvider>, InferError> + Send + 'static,
    C: FnMut(u64, &GenerationCheckpoint) -> Result<(), InferError> + Send + 'static,
{
    spawn_named::<InferCommand, InferUpdate, _>("infer", wake, move |commands, out| {
        let provider = build();
        match &provider {
            Ok(provider) => {
                if let Some(identity) = provider.session_identity() {
                    out.emit(InferUpdate::Session { identity });
                }
                out.emit(InferUpdate::Ready {
                    capability: provider.capability().clone(),
                });
            },
            Err(error) => out.emit(InferUpdate::LoadFailed {
                error: error.clone(),
            }),
        }

        let mut pending: VecDeque<(u64, GenerationRequest, Option<Option<GenerationCheckpoint>>)> =
            VecDeque::new();
        let mut cancelled: HashSet<u64> = HashSet::new();
        let mut paused: HashSet<u64> = HashSet::new();

        loop {
            if pending.is_empty() {
                match commands.recv() {
                    Ok(c) => absorb(c, &mut pending, &mut cancelled, &mut paused),
                    Err(_) => break,
                }
            }
            while let Ok(c) = commands.try_recv() {
                absorb(c, &mut pending, &mut cancelled, &mut paused);
            }

            let Some((id, mut request, checkpointed)) = pending.pop_front() else {
                continue;
            };
            if cancelled.remove(&id) {
                request.clear_private();
                out.emit(InferUpdate::Cancelled { id });
                continue;
            }

            if paused.remove(&id) {
                request.clear_private();
                out.emit(InferUpdate::Paused { id });
                continue;
            }
            out.emit(InferUpdate::Started { id });
            let streamed = out.clone();
            let mut was_cancelled = false;
            let mut was_paused = false;
            let mut should_stop = || {
                while let Ok(c) = commands.try_recv() {
                    absorb(c, &mut pending, &mut cancelled, &mut paused);
                }
                was_cancelled |= cancelled.remove(&id);
                was_paused |= paused.remove(&id);
                was_cancelled || was_paused
            };
            let result = provider
                .as_ref()
                .map_err(Clone::clone)
                .and_then(|provider| {
                    if let Some(resume) = checkpointed {
                        provider
                            .generate_checkpointed(
                                &request,
                                resume.as_ref(),
                                &mut |checkpoint| {
                                    commit(id, checkpoint)?;
                                    streamed.emit(InferUpdate::Checkpoint {
                                        id,
                                        checkpoint: checkpoint.clone(),
                                    });
                                    Ok(())
                                },
                                &mut should_stop,
                            )
                            .map(|checkpoint| {
                                if checkpoint.complete {
                                    checkpoint.text.clone()
                                } else {
                                    String::new()
                                }
                            })
                    } else {
                        provider.generate_streaming_controlled(
                            &request,
                            &mut |fragment| {
                                streamed.emit(InferUpdate::Fragment {
                                    id,
                                    text: fragment.to_string(),
                                });
                                ControlFlow::Continue(())
                            },
                            &mut should_stop,
                        )
                    }
                });
            request.clear_private();
            if was_paused
                && !was_cancelled
                && (result.is_ok() || matches!(result, Err(InferError::Interrupted)))
            {
                out.emit(InferUpdate::Paused { id });
                continue;
            }
            match (was_cancelled, result) {
                (true, _) => out.emit(InferUpdate::Cancelled { id }),
                (false, Ok(text)) => out.emit(InferUpdate::Finished { id, text }),
                (false, Err(error)) => out.emit(InferUpdate::Failed { id, error }),
            }
        }
    })
}

fn absorb(
    command: InferCommand,
    pending: &mut VecDeque<(u64, GenerationRequest, Option<Option<GenerationCheckpoint>>)>,
    cancelled: &mut HashSet<u64>,
    paused: &mut HashSet<u64>,
) {
    match command {
        InferCommand::Generate { id, request } => {
            paused.remove(&id);
            pending.push_back((id, request, None));
        },
        InferCommand::Checkpointed {
            id,
            request,
            resume,
        } => {
            paused.remove(&id);
            pending.push_back((id, request, Some(resume)));
        },
        InferCommand::Pause { id } => {
            paused.insert(id);
        },
        InferCommand::Cancel { id } => {
            cancelled.insert(id);
        },
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::infer::stub::StubInferenceProvider;

    fn no_wake() -> Wake {
        Arc::new(|| {})
    }

    #[test]
    fn load_failure_never_announces_ready_or_falls_back() {
        let failure = InferError::InvalidConfig("missing template".into());
        let expected = failure.clone();
        let (handle, updates) = spawn_inference_actor_fallible(no_wake(), move || Err(failure));
        for id in 0..2 {
            handle.command(InferCommand::Generate {
                id,
                request: GenerationRequest {
                    prompt: "ask".into(),
                    ..Default::default()
                },
            });
        }
        handle.join().unwrap();
        let got: Vec<_> = updates.iter().collect();
        assert_eq!(
            got[0],
            InferUpdate::LoadFailed {
                error: expected.clone()
            }
        );
        assert!(!got.iter().any(|update| matches!(
            update,
            InferUpdate::Ready { .. } | InferUpdate::Finished { .. }
        )));
        for id in 0..2 {
            assert!(got.contains(&InferUpdate::Failed {
                id,
                error: expected.clone()
            }));
        }
    }

    #[test]
    fn actor_streams_ready_started_fragments_finished_in_order() {
        let (handle, updates) = spawn_inference_actor(no_wake(), || {
            Box::new(StubInferenceProvider::new().with_response("ping", "pong pang"))
        });
        assert!(handle.command(InferCommand::Generate {
            id: 7,
            request: GenerationRequest {
                prompt: "ping".to_string(),
                ..Default::default()
            },
        }));
        handle.join().unwrap();

        let got: Vec<InferUpdate> = updates.iter().collect();
        assert!(
            matches!(&got[0], InferUpdate::Ready { capability } if capability.loader == "stub")
        );
        assert_eq!(got[1], InferUpdate::Started { id: 7 });
        assert_eq!(
            got[2],
            InferUpdate::Fragment {
                id: 7,
                text: "pong".to_string()
            }
        );
        assert_eq!(
            got[3],
            InferUpdate::Fragment {
                id: 7,
                text: " pang".to_string()
            }
        );
        assert_eq!(
            got[4],
            InferUpdate::Finished {
                id: 7,
                text: "pong pang".to_string()
            }
        );
        assert_eq!(got.len(), 5);
    }

    #[test]
    fn failed_generation_reports_error_with_id() {
        let (handle, updates) =
            spawn_inference_actor(no_wake(), || Box::new(StubInferenceProvider::new()));
        assert!(handle.command(InferCommand::Generate {
            id: 1,
            request: GenerationRequest::default(),
        }));
        handle.join().unwrap();

        let got: Vec<InferUpdate> = updates.iter().collect();
        assert!(matches!(
            got.last(),
            Some(InferUpdate::Failed {
                id: 1,
                error: InferError::InvalidRequest(_)
            })
        ));
    }

    #[test]
    fn sequential_requests_keep_their_correlation_ids() {
        let (handle, updates) = spawn_inference_actor(no_wake(), || {
            Box::new(
                StubInferenceProvider::new()
                    .with_response("a", "alpha")
                    .with_response("b", "beta"),
            )
        });
        for (id, prompt) in [(1u64, "a"), (2u64, "b")] {
            handle.command(InferCommand::Generate {
                id,
                request: GenerationRequest {
                    prompt: prompt.to_string(),
                    ..Default::default()
                },
            });
        }
        handle.join().unwrap();

        let got: Vec<InferUpdate> = updates.iter().collect();
        let finished: Vec<(u64, String)> = got
            .iter()
            .filter_map(|u| match u {
                InferUpdate::Finished { id, text } => Some((*id, text.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(
            finished,
            vec![(1, "alpha".to_string()), (2, "beta".to_string())]
        );
    }

    #[test]
    fn cancel_lands_mid_stream_and_suppresses_fragments() {
        let (handle, updates) = spawn_inference_actor(no_wake(), || {
            Box::new(StubInferenceProvider::new().with_response("q", "one two three four five"))
        });
        handle.command(InferCommand::Generate {
            id: 3,
            request: GenerationRequest {
                prompt: "q".to_string(),
                ..Default::default()
            },
        });
        handle.command(InferCommand::Cancel { id: 3 });
        handle.join().unwrap();

        let got: Vec<InferUpdate> = updates.iter().collect();
        assert!(got.contains(&InferUpdate::Cancelled { id: 3 }));
        assert!(
            !got.iter().any(|u| matches!(
                u,
                InferUpdate::Fragment { .. } | InferUpdate::Finished { .. }
            )),
            "no fragments or finish may leak past a cancel: {got:?}"
        );
    }

    #[test]
    fn cancel_drops_queued_request() {
        let (handle, updates) = spawn_inference_actor(no_wake(), || {
            Box::new(
                StubInferenceProvider::new()
                    .with_response("a", "alpha")
                    .with_response("b", "beta"),
            )
        });
        handle.command(InferCommand::Generate {
            id: 1,
            request: GenerationRequest {
                prompt: "a".to_string(),
                ..Default::default()
            },
        });
        handle.command(InferCommand::Generate {
            id: 2,
            request: GenerationRequest {
                prompt: "b".to_string(),
                ..Default::default()
            },
        });
        handle.command(InferCommand::Cancel { id: 2 });
        handle.join().unwrap();

        let got: Vec<InferUpdate> = updates.iter().collect();
        assert!(got.contains(&InferUpdate::Finished {
            id: 1,
            text: "alpha".to_string()
        }));
        assert!(got.contains(&InferUpdate::Cancelled { id: 2 }));
        assert!(
            !got.iter().any(|u| matches!(
                u,
                InferUpdate::Fragment { id: 2, .. } | InferUpdate::Finished { id: 2, .. }
            )),
            "a cancelled request must produce no fragments or finish: {got:?}"
        );
    }
}
