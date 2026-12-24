//! What an engine fills in for settings and data left out, recorded for the
//! result's realization (sim-adr-0016).

use crate::RealizedDefault;
use serde_json::Value;

/// The values filled in so far, in the order they were.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Defaults(pub Vec<RealizedDefault>);

impl Defaults {
    /// The value of `setting`, set to `default` when it has none.
    pub fn fill<T: Clone + Into<Value>>(
        &mut self,
        path: &str,
        setting: &mut Option<T>,
        default: T,
    ) -> T {
        if let Some(value) = setting {
            return value.clone();
        }
        self.note(path, default.clone());
        setting.insert(default).clone()
    }

    /// Records `value` as what stands at `path`, a JSON Pointer.
    pub fn note(&mut self, path: impl Into<String>, value: impl Into<Value>) {
        self.0.push(RealizedDefault {
            path: path.into(),
            value: value.into(),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::Defaults;

    #[test]
    fn a_given_setting_is_kept_and_a_missing_one_filled_and_recorded() {
        let mut d = Defaults::default();
        let (mut given, mut missing) = (Some(3), None);
        assert_eq!(d.fill("/a", &mut given, 1), 3);
        assert_eq!(d.fill("/b", &mut missing, 2), 2);
        assert_eq!((given, missing), (Some(3), Some(2)));
        let paths: Vec<&str> = d.0.iter().map(|r| r.path.as_str()).collect();
        assert_eq!(paths, ["/b"]);
    }
}
