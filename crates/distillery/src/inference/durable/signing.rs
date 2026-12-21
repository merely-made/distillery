use super::*;
use p2panda_core::operation::Builder;
use stickleback::{NamesPersona, sign_elsewhere};

impl NamesPersona for RunExt {
    fn persona_key(&self) -> Option<[u8; 32]> {
        self.persona
    }
}

pub(super) fn sign(
    author: &MeshAuthor,
    builder: Builder<RunExt>,
    address: RunExt,
) -> Result<Header<RunExt>, String> {
    sign_elsewhere(builder, address, author.public_key(), author.signer())
        .map_err(|refusal| format!("inference signing refused: {refusal}"))
}

#[cfg(test)]
mod tests {
    use super::super::tests::paused;
    use super::*;
    use muniment::MemoryBackend;
    use std::sync::atomic::AtomicBool;

    const PERSONA: [u8; 32] = [0x11; 32];

    fn address(persona: Option<[u8; 32]>) -> RunExt {
        RunExt {
            space: [7; 32],
            device: [1; 32],
            run: [3; 32],
            authority: Vec::new(),
            persona,
        }
    }

    fn builder() -> Builder<RunExt> {
        Header::builder()
            .body(b"sealed checkpoint")
            .seq_num(0)
            .backlink(None)
    }

    #[test]
    fn a_header_naming_no_persona_keeps_its_bytes() {
        let author = MeshAuthor::in_process(&Ed25519Keypair::from_seed([2; 32]));
        let header = sign(&author, builder(), address(author.persona())).unwrap();
        assert_eq!(
            header.hash().to_hex(),
            "74e5bb13ef91141471b7fcaa01e4a4ab6e43c2d5b8064320b006f2118ef05ae0"
        );
        assert_eq!(header.encode().len(), 258);
        assert_eq!(header.extensions.persona_key(), None);
    }

    #[test]
    fn an_author_with_a_persona_names_it() {
        let key = Ed25519Keypair::from_seed([2; 32]);
        let public = key.public_key().to_bytes();
        let named =
            MeshAuthor::elsewhere(public, PERSONA, move |bytes| Ok(key.sign(bytes).to_bytes()));
        let header = sign(&named, builder(), address(named.persona())).unwrap();
        let decoded = Header::<RunExt>::decode(&header.encode()).unwrap();
        assert_eq!(decoded.extensions.persona_key(), Some(PERSONA));
        assert_ne!(
            header.hash().to_hex(),
            "74e5bb13ef91141471b7fcaa01e4a4ab6e43c2d5b8064320b006f2118ef05ae0"
        );
    }

    #[test]
    fn a_refused_signature_writes_nothing_and_the_append_succeeds_later() {
        let key = Ed25519Keypair::from_seed([5; 32]);
        let public = key.public_key().to_bytes();
        let open = Arc::new(AtomicBool::new(false));
        let switch = open.clone();
        let author = MeshAuthor::elsewhere(public, PERSONA, move |bytes| {
            if switch.load(Ordering::Acquire) {
                Ok(key.sign(bytes).to_bytes())
            } else {
                Err("custody is locked".into())
            }
        });
        let journal = PersonaRunJournal::new(
            MemoryBackend::new(),
            [7; 32],
            author,
            PERSONA,
            mesh::Writers::default(),
            "a".into(),
            [9; 32],
        );
        let refused = journal.append(&paused()).unwrap_err();
        assert!(refused.contains("custody is locked"), "{refused}");
        assert!(pollster::block_on(journal.operations()).unwrap().is_empty());
        assert!(journal.load().unwrap().is_empty(), "nothing was written");

        open.store(true, Ordering::Release);
        journal.append(&paused()).unwrap();
        let operations = pollster::block_on(journal.operations()).unwrap();
        assert_eq!(operations.len(), 1);
        assert_eq!(operations[0].header.extensions.persona, Some(PERSONA));
        assert_eq!(journal.load().unwrap()[0].view.question, "secret question");
    }
}
