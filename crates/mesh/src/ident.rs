use serde::{Deserialize, Serialize};

pub const MAX_IDENT_LEN: usize = 128;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ResourceId(String);

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ImplementationId(String);

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum IdentError {
    #[error("identifier is empty")]
    Empty,
    #[error("identifier is longer than {MAX_IDENT_LEN} bytes")]
    TooLong,
    #[error("identifier must be `path/vN`, found {0:?}")]
    Shape(String),
    #[error("identifier path segment {0:?} is not lowercase alphanumeric")]
    Segment(String),
    #[error("identifier version {0:?} is not `vN`")]
    Version(String),
}

macro_rules! validated_ident {
    ($name:ident) => {
        impl $name {
            pub fn parse(raw: &str) -> Result<Self, IdentError> {
                validate(raw)?;
                Ok(Self(raw.to_string()))
            }

            pub fn as_str(&self) -> &str {
                &self.0
            }

            pub fn validate(&self) -> Result<(), IdentError> {
                validate(&self.0)
            }
        }

        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(&self.0)
            }
        }

        impl std::str::FromStr for $name {
            type Err = IdentError;

            fn from_str(raw: &str) -> Result<Self, IdentError> {
                Self::parse(raw)
            }
        }
    };
}

validated_ident!(ResourceId);
validated_ident!(ImplementationId);

fn validate(raw: &str) -> Result<(), IdentError> {
    if raw.is_empty() {
        return Err(IdentError::Empty);
    }
    if raw.len() > MAX_IDENT_LEN {
        return Err(IdentError::TooLong);
    }
    let Some((path, version)) = raw.rsplit_once('/') else {
        return Err(IdentError::Shape(raw.to_string()));
    };
    if path.is_empty() {
        return Err(IdentError::Shape(raw.to_string()));
    }
    for segment in path.split('.') {
        if !valid_segment(segment) {
            return Err(IdentError::Segment(segment.to_string()));
        }
    }
    let Some(digits) = version.strip_prefix('v') else {
        return Err(IdentError::Version(version.to_string()));
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(IdentError::Version(version.to_string()));
    }
    Ok(())
}

fn valid_segment(segment: &str) -> bool {
    let bytes = segment.as_bytes();
    let (Some(first), Some(last)) = (bytes.first(), bytes.last()) else {
        return false;
    };
    let edge = |b: &u8| b.is_ascii_lowercase() || b.is_ascii_digit();
    edge(first) && edge(last) && bytes.iter().all(|b| edge(b) || matches!(b, b'-' | b'_'))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_ids_parse_and_round_trip() {
        for raw in [
            "esp.embed.lexical/v1",
            "mesh.echo/v1",
            "mesh.blake3/v1",
            "a/v0",
            "burn.matmul_f32/v12",
            "some-vendor.thing/v3",
        ] {
            let id = ResourceId::parse(raw).unwrap_or_else(|e| panic!("{raw}: {e}"));
            assert_eq!(id.as_str(), raw);
            assert_eq!(id.to_string(), raw);
            assert!(ImplementationId::parse(raw).is_ok());
        }
    }

    #[test]
    fn malformed_ids_are_refused() {
        for raw in [
            "",
            "no-version",
            "esp.embed.lexical/",
            "esp.embed.lexical/1",
            "esp.embed.lexical/vx",
            "/v1",
            "esp..embed/v1",
            "ESP.embed/v1",
            "esp.embed lexical/v1",
        ] {
            assert!(
                ResourceId::parse(raw).is_err(),
                "{raw:?} should not parse as a resource id"
            );
        }
        let long = format!("{}/v1", "a".repeat(MAX_IDENT_LEN));
        assert_eq!(ResourceId::parse(&long), Err(IdentError::TooLong));
    }

    #[test]
    fn a_decoded_id_is_revalidated() {
        let forged: ResourceId = p2panda_core::cbor::decode_cbor(
            p2panda_core::cbor::encode_cbor(&"NOT AN ID")
                .unwrap()
                .as_slice(),
        )
        .unwrap();
        assert!(forged.validate().is_err());
    }

    #[test]
    fn ids_order_and_hash_as_their_text() {
        let a = ResourceId::parse("esp.embed.lexical/v1").unwrap();
        let b = ResourceId::parse("mesh.echo/v1").unwrap();
        assert!(a < b);
        assert_eq!(a, ResourceId::parse("esp.embed.lexical/v1").unwrap());
    }
}
