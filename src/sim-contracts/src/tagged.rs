//! Discriminated unions read and written through `serde_json::Value`.
//!
//! serde's internally tagged enums and `flatten` buffer their input, and
//! with serde_json's `arbitrary_precision` feature (which a workspace
//! dependency turns on) buffered numbers no longer read as `f64`. These
//! unions therefore read the whole object as a `Value`, take the tag out,
//! and read the member from what is left; writing puts the tag back.

/// Defines an enum with one newtype variant per tag value.
macro_rules! tagged_union {
    (
        $(#[$meta:meta])*
        pub enum $name:ident tag $tag:literal {
            $($lit:literal => $variant:ident($ty:ty)),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Debug, PartialEq)]
        pub enum $name {
            $($variant($ty)),+
        }

        impl serde::Serialize for $name {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                let (tag, member) = match self {
                    $(Self::$variant(member) => ($lit, serde_json::to_value(member)),)+
                };
                $crate::tagged::with_tag($tag, tag, member)
                    .map_err(serde::ser::Error::custom)?
                    .serialize(serializer)
            }
        }

        impl<'de> serde::Deserialize<'de> for $name {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                use serde::de::Error as _;
                let value = serde_json::Value::deserialize(deserializer)?;
                let (tag, rest) = $crate::tagged::split_tag($tag, value).map_err(D::Error::custom)?;
                match tag.as_str() {
                    $($lit => serde_json::from_value(rest).map(Self::$variant).map_err(D::Error::custom),)+
                    other => Err(D::Error::unknown_variant(other, &[$($lit),+])),
                }
            }
        }
    };
}

pub(crate) use tagged_union;

use serde_json::Value;

/// `member` as an object with `key: tag` added.
pub(crate) fn with_tag(
    key: &str,
    tag: &str,
    member: Result<Value, serde_json::Error>,
) -> Result<Value, String> {
    match member.map_err(|error| error.to_string())? {
        Value::Object(mut map) => {
            map.insert(key.to_owned(), Value::String(tag.to_owned()));
            Ok(Value::Object(map))
        }
        _ => Err(format!("a `{key}` union member is not an object")),
    }
}

/// The tag under `key` and the object without it.
pub(crate) fn split_tag(key: &str, value: Value) -> Result<(String, Value), String> {
    let Value::Object(mut map) = value else {
        return Err(format!("expected an object with `{key}`"));
    };
    match map.remove(key) {
        Some(Value::String(tag)) => Ok((tag, Value::Object(map))),
        _ => Err(format!("missing field `{key}`")),
    }
}
