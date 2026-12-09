// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Who signs a mesh operation, and where the key is.
//!
//! A [`MeshAuthor`] is the author's public key, the persona master key its
//! operations name (persona document D53), and a function that signs bytes
//! or says why it did not. The key may sit in this process
//! ([`MeshAuthor::in_process`]) or elsewhere, in custody
//! ([`MeshAuthor::elsewhere`]); every authoring path takes this type, so the
//! two are signed the same way (D55, `stickleback::sign_elsewhere`).

use std::fmt;
use std::sync::Arc;

use identity::{Ed25519Keypair, Ed25519PublicKey, Ed25519Signature};
pub use stickleback::SigningRefusal;

type Sign = dyn Fn(&[u8]) -> Result<[u8; 64], String> + Send + Sync;

/// A mesh author: public key, the persona it names, and its signer.
#[derive(Clone)]
pub struct MeshAuthor {
    public: [u8; 32],
    persona: Option<[u8; 32]>,
    sign: Arc<Sign>,
}

impl MeshAuthor {
    /// An author whose key is in this process. Its operations name no
    /// persona, as every operation did before D53.
    pub fn in_process(keypair: &Ed25519Keypair) -> Self {
        let held = keypair.clone();
        Self {
            public: keypair.public_key().to_bytes(),
            persona: None,
            sign: Arc::new(move |bytes| Ok(held.sign(bytes).to_bytes())),
        }
    }

    /// An author whose key is held elsewhere, acting for the persona with
    /// master key `persona`. `sign` takes the bytes to the key and brings
    /// the signature back, or says why there is none.
    pub fn elsewhere<F>(public: [u8; 32], persona: [u8; 32], sign: F) -> Self
    where
        F: Fn(&[u8]) -> Result<[u8; 64], String> + Send + Sync + 'static,
    {
        Self {
            public,
            persona: Some(persona),
            sign: Arc::new(sign),
        }
    }

    /// The author key: the operation's writer.
    pub fn public_key(&self) -> [u8; 32] {
        self.public
    }

    /// The persona master key the author's operations name, if any.
    pub fn persona(&self) -> Option<[u8; 32]> {
        self.persona
    }

    /// The signing function, for `stickleback::sign_elsewhere`.
    pub(crate) fn signer(&self) -> impl Fn(&[u8]) -> Result<[u8; 64], String> + '_ {
        |bytes| (self.sign)(bytes)
    }

    /// Sign `bytes` and check the signature under the author key.
    ///
    /// # Errors
    ///
    /// [`SigningRefusal`]: the key is no key, the signer refused, or what it
    /// returned does not verify.
    pub fn sign(&self, bytes: &[u8]) -> Result<[u8; 64], SigningRefusal> {
        let key = Ed25519PublicKey::from_bytes(&self.public)
            .map_err(|_| SigningRefusal::InvalidWriter)?;
        let made = (self.sign)(bytes).map_err(SigningRefusal::Refused)?;
        if key.verify(bytes, &Ed25519Signature::from_bytes(&made)) {
            Ok(made)
        } else {
            Err(SigningRefusal::WrongSignature)
        }
    }
}

impl fmt::Debug for MeshAuthor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MeshAuthor")
            .field("public", &self.public)
            .field("persona", &self.persona)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_author_is_shared_across_threads_and_shows_no_secret() {
        fn shared<T: Clone + Send + Sync>() {}
        shared::<MeshAuthor>();
        let author = MeshAuthor::in_process(&Ed25519Keypair::from_seed([3; 32]));
        let shown = format!("{author:?}");
        assert!(shown.starts_with("MeshAuthor"));
        assert!(!shown.contains("sign"));
    }

    #[test]
    fn a_refusal_or_a_wrong_signature_signs_nothing() {
        let key = Ed25519Keypair::from_seed([4; 32]);
        let public = key.public_key().to_bytes();
        let refused = MeshAuthor::elsewhere(public, [9; 32], |_| Err("locked".into()));
        assert_eq!(
            refused.sign(b"claim"),
            Err(SigningRefusal::Refused("locked".into()))
        );
        let other = Ed25519Keypair::from_seed([5; 32]);
        let wrong = MeshAuthor::elsewhere(public, [9; 32], move |bytes| {
            Ok(other.sign(bytes).to_bytes())
        });
        assert_eq!(wrong.sign(b"claim"), Err(SigningRefusal::WrongSignature));
        let held = MeshAuthor::in_process(&key);
        assert_eq!(held.sign(b"claim"), Ok(key.sign(b"claim").to_bytes()));
        assert_eq!(held.persona(), None);
    }
}
