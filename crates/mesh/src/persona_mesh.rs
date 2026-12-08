// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! A mesh named from a persona's id (persona document D56).
//!
//! The id is `blake3::derive_key(context, persona UUID bytes)`: the same on
//! every device of the persona and across rotations, and computable without
//! the master's secret. Anyone who knows the persona can compute it, so who
//! gets in rests on the documents, not on the id.

/// The mesh id `context` names for the persona whose master key is
/// `master`. The context is the product's own fixed string.
pub fn persona_mesh_id(context: &str, master: &[u8; 32]) -> [u8; 32] {
    blake3::derive_key(context, insigne::persona_uuid(master).as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_id_depends_on_the_context_and_the_persona_alone() {
        let id = persona_mesh_id("test.mesh.v1", &[1; 32]);
        assert_eq!(id, persona_mesh_id("test.mesh.v1", &[1; 32]));
        assert_ne!(id, persona_mesh_id("test.mesh.v2", &[1; 32]));
        assert_ne!(id, persona_mesh_id("test.mesh.v1", &[2; 32]));
        let uuid = insigne::persona_uuid(&[1; 32]);
        assert_eq!(id, blake3::derive_key("test.mesh.v1", uuid.as_bytes()));
    }
}
