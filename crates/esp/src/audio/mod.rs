#[cfg(feature = "audio-separation")]
pub mod separation;
#[cfg(feature = "audio-transcription")]
pub mod transcription;
#[cfg(feature = "audio-core")]
pub mod weights;

pub const AUDIO_MODELS_MANIFEST: &str = include_str!("models.json");

#[cfg(feature = "audio-core")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("cancelled")]
pub struct Cancelled;

#[cfg(feature = "audio-core")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelFile<'a> {
    pub role: &'a str,
    pub path: &'a std::path::Path,
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use serde_json::Value;

    use super::AUDIO_MODELS_MANIFEST;

    const FORMATS: [&str; 6] = [
        "pytorch-checkpoint",
        "safetensors",
        "gguf",
        "msst-yaml",
        "json",
        "yaml",
    ];

    fn text<'a>(value: &'a Value, key: &str) -> &'a str {
        value[key]
            .as_str()
            .filter(|text| !text.is_empty())
            .unwrap_or_else(|| panic!("{key} missing or empty in {value}"))
    }

    fn is_hex(text: &str, digits: usize) -> bool {
        text.len() == digits && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    }

    fn names(row: &Value, key: &str) {
        let list = row[key]
            .as_array()
            .unwrap_or_else(|| panic!("{key} in {row}"));
        let unique: BTreeSet<&str> = list.iter().filter_map(Value::as_str).collect();
        assert!(
            !list.is_empty() && unique.len() == list.len(),
            "{key}: {list:?}"
        );
        assert!(
            unique
                .iter()
                .all(|name| !name.is_empty() && **name == name.to_lowercase()),
            "{key}: {list:?}"
        );
    }

    fn file<'a>(id: &str, revision: &str, fetched: bool, entry: &'a Value) -> (&'a str, &'a str) {
        let name = text(entry, "file");
        text(entry, "role");
        assert!(
            FORMATS.contains(&text(entry, "format")),
            "{id}: {name} format"
        );
        assert!(
            entry["bytes"].as_u64().is_some_and(|bytes| bytes > 0),
            "{id}: {name} bytes"
        );
        let sha256 = text(entry, "sha256");
        assert!(is_hex(sha256, 64), "{id}: {name} sha256");
        if let Some(blob) = entry.get("git_blob") {
            assert!(
                blob.as_str().is_some_and(|blob| is_hex(blob, 40)),
                "{id}: {name} git_blob"
            );
        }
        if fetched {
            let url = text(entry, "url");
            assert!(
                url.starts_with("https://")
                    && url.contains(revision)
                    && url.ends_with(&format!("/{name}")),
                "{id}: {name} url"
            );
        } else {
            assert!(
                entry.get("url").is_none(),
                "{id}: {name} is derived and has a url"
            );
            text(entry, "from");
            text(entry, "how");
        }
        (name, sha256)
    }

    #[test]
    fn manifest_rows_are_complete_and_pinned() {
        let manifest: Value =
            serde_json::from_str(AUDIO_MODELS_MANIFEST).expect("models.json parses");
        assert_eq!(manifest["schema"], "esp.audio-models/v1");
        let rows = manifest["models"].as_array().expect("models");
        assert!(!rows.is_empty());
        let mut ids = BTreeSet::new();
        let mut placed = BTreeMap::new();
        for row in rows {
            let id = text(row, "id");
            assert!(ids.insert(id), "{id} twice");
            for key in ["name", "architecture", "model_id", "card"] {
                text(row, key);
            }
            let (directory, revision) = (text(row, "directory"), text(row, "revision"));
            assert!(is_hex(revision, 40), "{id}: revision");
            match &row["license"] {
                Value::Null => {
                    text(row, "license_note");
                },
                Value::String(license) => assert!(!license.is_empty(), "{id}: license"),
                other => panic!("{id}: license {other}"),
            }
            assert!(
                row["sample_rate"].as_u64().is_some_and(|rate| rate > 0),
                "{id}: rate"
            );
            match text(row, "task") {
                "separation" => {
                    assert_eq!(row["channels"], 2, "{id}");
                    names(row, "stems");
                },
                "transcription" => {
                    assert_eq!(row["channels"], 1, "{id}");
                    names(row, "languages");
                },
                task => panic!("{id}: task {task}"),
            }
            let artifacts = row["artifacts"].as_array().expect("artifacts");
            assert!(
                artifacts.iter().any(|a| a["role"] == "weights"),
                "{id}: no weights"
            );
            let derived = row["derived"]
                .as_array()
                .map(Vec::as_slice)
                .unwrap_or_default();
            let entries = artifacts
                .iter()
                .map(|artifact| (true, artifact))
                .chain(derived.iter().map(|made| (false, made)));
            let mut files = BTreeSet::new();
            for (fetched, entry) in entries {
                let (name, sha256) = file(id, revision, fetched, entry);
                assert!(files.insert(name), "{id}: {name} twice");
                if let Some(other) = placed.insert((directory, name), sha256) {
                    assert_eq!(other, sha256, "{directory}/{name} names two files");
                }
            }
            let on = text(&row["matched"], "on").as_bytes();
            assert!(
                on.len() == 10 && on[4] == b'-' && on[7] == b'-',
                "{id}: matched.on"
            );
            text(&row["matched"], "how");
        }
    }
}
