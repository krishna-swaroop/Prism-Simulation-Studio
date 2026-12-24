//! Removes from a JSON value every object member the target type does not
//! name, so that a decoder sealed with `deny_unknown_fields` accepts it.
//!
//! The walk is a `serde` deserializer over `&mut Value` driven by the
//! target type's own `Deserialize`: each struct reports its field names
//! through `deserialize_struct`, and members outside them are removed
//! before the struct sees the map. So the known fields always come from
//! the decoder's types and need no second schema. Two limits follow from
//! `serde`: inside an untagged or content-carrying enum the variant is
//! decoded from buffered content, which this walk does not reach, so an
//! unknown member there still fails; and a struct field named but
//! unknown to a newer producer is never "unknown" here.

use serde::de::{
    self, DeserializeOwned, DeserializeSeed, Deserializer, IntoDeserializer, MapAccess, SeqAccess,
    Visitor,
};
use serde_json::{Error, Value};
use std::cell::Cell;

/// Removes from `value` every member that `T` does not decode; returns
/// whether there were any.
///
/// # Errors
/// When `value` does not decode as `T` once the unknown members are gone.
pub(crate) fn strip_unknown<T: DeserializeOwned>(value: &mut Value) -> Result<bool, Error> {
    let removed = Cell::new(false);
    T::deserialize(Walk {
        value,
        removed: &removed,
    })?;
    Ok(removed.get())
}

struct Walk<'v, 'r> {
    value: &'v mut Value,
    removed: &'r Cell<bool>,
}

/// Scalar requests go to `serde_json`'s own deserializer for the value, so
/// numbers decode exactly as `serde_json::from_value` decodes them.
macro_rules! scalar {
    ($($method:ident),*) => {$(
        fn $method<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
            self.value.clone().$method(visitor)
        }
    )*};
}

impl<'de> Deserializer<'de> for Walk<'_, '_> {
    type Error = Error;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        match self.value {
            Value::Object(map) => visitor.visit_map(Members {
                members: map.iter_mut(),
                pending: None,
                removed: self.removed,
            }),
            Value::Array(items) => visitor.visit_seq(Items {
                items: items.iter_mut(),
                removed: self.removed,
            }),
            other => other.clone().deserialize_any(visitor),
        }
    }

    fn deserialize_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Error> {
        if let Value::Object(map) = &mut *self.value {
            let before = map.len();
            map.retain(|key, _| fields.contains(&key.as_str()));
            self.removed.set(self.removed.get() || map.len() < before);
        }
        self.deserialize_any(visitor)
    }

    fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        if self.value.is_null() {
            visitor.visit_none()
        } else {
            visitor.visit_some(self)
        }
    }

    fn deserialize_newtype_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        visitor: V,
    ) -> Result<V::Value, Error> {
        visitor.visit_newtype_struct(self)
    }

    fn deserialize_enum<V: Visitor<'de>>(
        self,
        name: &'static str,
        variants: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Error> {
        self.value.clone().deserialize_enum(name, variants, visitor)
    }

    fn deserialize_ignored_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        visitor.visit_unit()
    }

    fn deserialize_seq<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        self.deserialize_any(visitor)
    }

    fn deserialize_tuple<V: Visitor<'de>>(
        self,
        _len: usize,
        visitor: V,
    ) -> Result<V::Value, Error> {
        self.deserialize_any(visitor)
    }

    fn deserialize_tuple_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        _len: usize,
        visitor: V,
    ) -> Result<V::Value, Error> {
        self.deserialize_any(visitor)
    }

    fn deserialize_map<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        self.deserialize_any(visitor)
    }

    fn deserialize_unit_struct<V: Visitor<'de>>(
        self,
        name: &'static str,
        visitor: V,
    ) -> Result<V::Value, Error> {
        self.value.clone().deserialize_unit_struct(name, visitor)
    }

    scalar!(
        deserialize_bool,
        deserialize_i8,
        deserialize_i16,
        deserialize_i32,
        deserialize_i64,
        deserialize_i128,
        deserialize_u8,
        deserialize_u16,
        deserialize_u32,
        deserialize_u64,
        deserialize_u128,
        deserialize_f32,
        deserialize_f64,
        deserialize_char,
        deserialize_str,
        deserialize_string,
        deserialize_bytes,
        deserialize_byte_buf,
        deserialize_unit,
        deserialize_identifier
    );
}

struct Members<'v, 'r> {
    members: serde_json::map::IterMut<'v>,
    pending: Option<&'v mut Value>,
    removed: &'r Cell<bool>,
}

impl<'de> MapAccess<'de> for Members<'_, '_> {
    type Error = Error;

    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, Error> {
        let Some((key, value)) = self.members.next() else {
            return Ok(None);
        };
        let decoded =
            seed.deserialize(IntoDeserializer::<Error>::into_deserializer(key.as_str()))?;
        self.pending = Some(value);
        Ok(Some(decoded))
    }

    fn next_value_seed<S: DeserializeSeed<'de>>(&mut self, seed: S) -> Result<S::Value, Error> {
        let value = self
            .pending
            .take()
            .ok_or_else(|| de::Error::custom("a map value was asked for before its key"))?;
        seed.deserialize(Walk {
            value,
            removed: self.removed,
        })
    }
}

struct Items<'v, 'r> {
    items: std::slice::IterMut<'v, Value>,
    removed: &'r Cell<bool>,
}

impl<'de> SeqAccess<'de> for Items<'_, '_> {
    type Error = Error;

    fn next_element_seed<S: DeserializeSeed<'de>>(
        &mut self,
        seed: S,
    ) -> Result<Option<S::Value>, Error> {
        let Some(value) = self.items.next() else {
            return Ok(None);
        };
        seed.deserialize(Walk {
            value,
            removed: self.removed,
        })
        .map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::strip_unknown;
    use serde::Deserialize;
    use serde_json::json;

    #[derive(Deserialize, Debug, PartialEq)]
    #[serde(deny_unknown_fields)]
    struct Inner {
        a: i32,
        #[serde(default)]
        b: Option<String>,
    }

    #[derive(Deserialize, Debug, PartialEq)]
    #[serde(deny_unknown_fields)]
    struct Outer {
        name: String,
        items: Vec<Inner>,
        one: Option<Inner>,
        #[serde(rename = "type")]
        kind: String,
    }

    #[test]
    fn unknown_members_are_removed_at_every_depth() {
        let mut value = json!({
            "name": "n",
            "extra": {"deep": [1, 2]},
            "items": [{"a": 1}, {"a": 2, "b": "x", "later": true}],
            "one": {"a": 3, "c": null},
            "type": "t"
        });
        assert!(strip_unknown::<Outer>(&mut value).is_ok_and(|removed| removed));
        let decoded: Result<Outer, _> = serde_json::from_value(value.clone());
        assert!(decoded.is_ok(), "{decoded:?}");
        assert!(strip_unknown::<Outer>(&mut value).is_ok_and(|removed| !removed));
    }

    #[test]
    fn a_value_of_the_wrong_shape_still_fails() {
        let mut value = json!({"name": "n", "items": "no", "one": null, "type": "t"});
        assert!(strip_unknown::<Outer>(&mut value).is_err());
    }
}
