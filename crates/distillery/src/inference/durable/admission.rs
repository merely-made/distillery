use super::*;
use mesh::Writers;

pub(super) const UNLISTED: &str = "writer-unlisted";

#[derive(Clone)]
pub(super) struct Policy {
    pub(super) space: [u8; 32],
    pub(super) author: [u8; 32],
    pub(super) writers: Option<([u8; 32], Writers)>,
    pub(super) group: Option<Arc<dyn RunGroupProtection>>,
    pub(super) key: Arc<Mutex<Option<Zeroizing<[u8; 32]>>>>,
    pub(super) has_parent: Arc<dyn Fn(&Hash, &[u8; 32]) -> Result<bool, String> + Send + Sync>,
}

impl OperationPolicy<RunExt> for Policy {
    type LogId = ([u8; 32], [u8; 32]);
    fn admit(&self, op: &Operation<RunExt>) -> Result<Admission<Self::LogId>, Reject> {
        let key = self.key.lock().unwrap();
        if key.is_none() {
            return Err(Reject::new("inference-locked", "inference data is locked"));
        }
        if op.header.extensions.space != self.space {
            return Err(Reject::new(
                "wrong-space",
                "inference log addresses another space",
            ));
        }
        if op.header.payload_size > 1024 * 1024 || op.body.is_none() {
            return Err(Reject::new(
                "invalid-checkpoint",
                "missing or oversized encrypted checkpoint",
            ));
        }
        if let Some(group) = &self.group {
            let clear = Zeroizing::new(
                group
                    .admit(
                        *op.header.verifying_key.as_bytes(),
                        &op.header.extensions,
                        op.body.as_ref().unwrap().as_bytes(),
                    )
                    .map_err(|error| Reject::new("private-inference", error))?,
            );
            let mut delta: Delta = serde_json::from_slice(&clear)
                .map_err(|error| Reject::new("invalid-checkpoint", error.to_string()))?;
            delta.tokens.zeroize();
            delta.text.zeroize();
            delta
                .check_semantics()
                .map_err(|error| Reject::new("checkpoint-semantics", error))?;
            if let Some(parent) = &delta.parent {
                let parent: Hash = parent
                    .parse()
                    .map_err(|_| Reject::new("invalid-checkpoint", "invalid checkpoint parent"))?;
                if !(self.has_parent)(&parent, &op.header.extensions.run)
                    .map_err(|error| Reject::new("checkpoint-store", error))?
                {
                    return Err(Reject::new(
                        "missing-parent",
                        "missing checkpoint parent; retry after its parent",
                    ));
                }
            }
            if delta.record.as_ref().is_some_and(|record| {
                *Hash::digest(record.view.run.as_bytes()).as_bytes() != op.header.extensions.run
            }) {
                return Err(Reject::new(
                    "invalid-checkpoint",
                    "checkpoint addresses another run",
                ));
            }
        } else {
            self.admit_writer(op)?;
        }
        Ok(Admission::keep(StoreTarget::new(
            Topic::from(self.space),
            (op.header.extensions.run, op.header.extensions.device),
        )))
    }
}

impl Policy {
    fn admit_writer(&self, op: &Operation<RunExt>) -> Result<(), Reject> {
        let wrong = || {
            Reject::new(
                "wrong-persona",
                "inference log requires a writer of this persona",
            )
        };
        let Some((persona, writers)) = &self.writers else {
            return Err(wrong());
        };
        let address = &op.header.extensions;
        if !address.authority.is_empty() || address.persona.is_some_and(|named| named != *persona) {
            return Err(wrong());
        }
        let writer = op.header.verifying_key.as_bytes();
        if *writer == self.author {
            return Ok(());
        }
        match writers.persona_of(writer) {
            Some(master) if master == *persona => Ok(()),
            Some(_) => Err(wrong()),
            None => Err(Reject::new(
                UNLISTED,
                "writer is not listed for this persona yet; fetched again when the directory changes",
            )),
        }
    }

    pub(super) fn directory_now(&self) -> Option<Arc<mesh::DeviceDirectory>> {
        self.writers.as_ref().map(|(_, writers)| writers.current())
    }
}
