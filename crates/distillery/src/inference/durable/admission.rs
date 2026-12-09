// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Who may write a run journal (persona document D68).
//!
//! Inside a graph's key group the host's [`RunGroupProtection`] admits.
//! Outside one, this journal's own author is admitted, and any other author
//! only when the mesh board's directory ([`Writers`]) resolves it to this
//! journal's persona: a listed device, or an attested one until P5 (D58).
//! A header that names a persona must name this one (D53). An author the
//! directory does not know yet is refused as [`UNLISTED`] and fetched again
//! when the directory changes.

use super::*;
use mesh::Writers;

/// The refusal of an author the directory resolves to nobody, yet.
pub(super) const UNLISTED: &str = "writer-unlisted";

#[derive(Clone)]
pub(super) struct Policy {
    pub(super) space: [u8; 32],
    /// This journal's own author key.
    pub(super) author: [u8; 32],
    /// This journal's persona master key and who writes for it. `None`
    /// inside a group, whose protection admits.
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
            // Verify the attested writer and authenticated group envelope before
            // insertion. Merely knowing this topic or endpoint grants nothing.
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
            // The parsed suffix is not needed for admission. Clear it even if
            // the address or parent check below refuses the operation.
            delta.tokens.zeroize();
            delta.text.zeroize();
            delta
                .check_semantics()
                .map_err(|error| Reject::new("checkpoint-semantics", error))?;
            // Never persist a dangling cross-device child. A crash while
            // catching up must leave a causally closed store that can reopen;
            // LogSync can offer the child again after its parent is admitted.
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
    /// Outside a group: this journal's own author, or a writer the
    /// directory resolves to this journal's persona.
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

    /// The directory as admission reads it, to tell a change that raced a
    /// refusal.
    pub(super) fn directory_now(&self) -> Option<Arc<mesh::DeviceDirectory>> {
        self.writers.as_ref().map(|(_, writers)| writers.current())
    }
}
