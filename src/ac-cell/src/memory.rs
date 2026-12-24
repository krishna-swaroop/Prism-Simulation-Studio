//! The memory this machine or container has.

/// The memory this process may use, bytes: the machine's physical memory
/// (`/proc/meminfo` on Linux, the worker; `sysctl hw.memsize` on macOS; the
/// computer system's CIM record on Windows), capped on Linux by the
/// container's limit (`container_limit`); `None` when nothing answers.
#[must_use]
pub fn physical() -> Option<usize> {
    if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
        let total = text
            .lines()
            .find(|l| l.starts_with("MemTotal:"))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|kb| kb.parse::<usize>().ok())
            .map(|kb| kb * 1024);
        return match (total, container_limit()) {
            (Some(t), Some(c)) => Some(t.min(c)),
            (t, c) => t.or(c),
        };
    }
    let (program, args): (&str, &[&str]) = if cfg!(windows) {
        (
            "powershell",
            &[
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory",
            ],
        )
    } else {
        ("sysctl", &["-n", "hw.memsize"])
    };
    let out = std::process::Command::new(program)
        .args(args)
        .output()
        .ok()?;
    String::from_utf8(out.stdout).ok()?.trim().parse().ok()
}

/// The memory limit of this process's control group (a container's limit),
/// bytes: cgroup v2 `memory.max`, else v1 `memory.limit_in_bytes`; `None`
/// when neither is set or the limit is "max".
fn container_limit() -> Option<usize> {
    [
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    ]
    .iter()
    .find_map(|p| std::fs::read_to_string(p).ok())
    .and_then(|t| parse_limit(&t))
}

/// A cgroup memory limit file's value: a byte count, or `None` for "max".
fn parse_limit(text: &str) -> Option<usize> {
    text.trim().parse::<usize>().ok().filter(|&b| b > 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cgroup_limits_parse() {
        assert_eq!(parse_limit("17179869184\n"), Some(17_179_869_184));
        assert_eq!(parse_limit("max\n"), None);
        assert_eq!(parse_limit("0"), None);
        assert_eq!(parse_limit(""), None);
    }
}
