//! `prism.sim.progress` a0 lines on stdout.

use sim_contracts::{ProgressBody, ProgressEvent};
use std::io::Write;
use std::time::{SystemTime, UNIX_EPOCH};

pub struct Progress {
    job_id: String,
    seq: u64,
}

impl Progress {
    pub fn new(job_id: &str) -> Self {
        Self {
            job_id: job_id.to_owned(),
            seq: 0,
        }
    }

    pub fn emit(&mut self, body: ProgressBody) {
        let event = ProgressEvent {
            schema: "prism.sim.progress",
            version: "a0",
            job_id: self.job_id.clone(),
            seq: self.seq,
            at: utc_now(),
            body,
        };
        self.seq += 1;
        if let Ok(line) = serde_json::to_string(&event) {
            let mut out = std::io::stdout().lock();
            let _ = writeln!(out, "{line}");
            let _ = out.flush();
        }
    }

    pub fn stage(&mut self, stage: &str) {
        self.emit(ProgressBody::Stage {
            stage: stage.to_owned(),
        });
    }

    pub fn fraction(&mut self, fraction: f64, message: &str) {
        self.emit(ProgressBody::Progress {
            fraction,
            message: Some(message.to_owned()),
        });
    }

    pub fn log(&mut self, level: &str, message: String) {
        self.emit(ProgressBody::Log {
            level: level.to_owned(),
            message,
        });
    }
}

/// RFC 3339 UTC timestamp with millisecond precision, without a date crate.
#[must_use]
pub fn utc_now() -> String {
    let elapsed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    format_utc(elapsed.as_secs(), elapsed.subsec_millis())
}

fn format_utc(seconds: u64, millis: u32) -> String {
    let days = i64::try_from(seconds / 86_400).unwrap_or(0);
    let rest = seconds % 86_400;
    let (year, month, day) = civil_from_days(days);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{millis:03}Z",
        rest / 3600,
        (rest % 3600) / 60,
        rest % 60
    )
}

/// Howard Hinnant's days-to-civil conversion.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    (
        year,
        u32::try_from(month).unwrap_or(1),
        u32::try_from(day).unwrap_or(1),
    )
}

#[cfg(test)]
mod tests {
    #[test]
    fn formats_known_instants() {
        assert_eq!(super::format_utc(0, 0), "1970-01-01T00:00:00.000Z");
        assert_eq!(
            super::format_utc(1_791_934_641, 689),
            "2026-10-13T23:37:21.689Z"
        );
        assert_eq!(
            super::format_utc(951_782_400, 5),
            "2000-02-29T00:00:00.005Z"
        );
    }
}
