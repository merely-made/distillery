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
