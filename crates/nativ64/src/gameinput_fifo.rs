//! `NATIV64_INPUT_FIFO`: live button presses written to a named pipe, for unattended runs.
//!
//! Each line is one or more events `<mask hex>[+<seconds>]` separated by spaces or commas
//! (`8`, `4+1`, `8 8 4`). Events of a line are pressed in sequence with a 0.3 s gap, after any
//! press still queued. The parser and the queue are pure; a small thread feeds them.

use std::collections::VecDeque;
use std::io::Read;
use std::os::unix::ffi::OsStrExt;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Default hold time of an event, in seconds.
pub const DEFAULT_HOLD: f64 = 0.3;
/// Gap between two events of a sequence, in seconds.
pub const GAP: f64 = 0.3;

/// Parses one line into `(mask, hold seconds)` events. An empty line is `Ok` with no events;
/// any bad event rejects the whole line.
pub fn parse_line(line: &str) -> Result<Vec<(u32, f64)>, String> {
    let mut events = Vec::new();
    for token in line
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|t| !t.is_empty())
    {
        let (mask, hold) = match token.split_once('+') {
            Some((mask, hold)) => (
                mask,
                hold.parse::<f64>().map_err(|e| format!("{token:?}: {e}"))?,
            ),
            None => (token, DEFAULT_HOLD),
        };
        let mask = mask.trim_start_matches("0x");
        let mask = u32::from_str_radix(mask, 16).map_err(|e| format!("{token:?}: {e}"))?;
        if !(hold > 0.0 && hold.is_finite()) {
            return Err(format!("{token:?}: hold must be positive"));
        }
        events.push((mask, hold));
    }
    Ok(events)
}

/// Pending presses: `(mask, start, end)` in seconds on one clock.
#[derive(Default)]
pub struct Queue(VecDeque<(u32, f64, f64)>);

impl Queue {
    /// Schedules `events` in sequence, starting at `now` or after the queue's last press plus
    /// the gap, whichever is later.
    pub fn push(&mut self, now: f64, events: &[(u32, f64)]) {
        let mut at = self.0.back().map_or(now, |&(_, _, end)| now.max(end + GAP));
        for &(mask, hold) in events {
            self.0.push_back((mask, at, at + hold));
            at += hold + GAP;
        }
    }

    /// The buttons held at `now`; finished presses are dropped.
    pub fn buttons_at(&mut self, now: f64) -> u32 {
        while self.0.front().is_some_and(|&(_, _, end)| end <= now) {
            self.0.pop_front();
        }
        self.0
            .iter()
            .filter(|&&(_, start, _)| start <= now)
            .fold(0, |all, &(mask, _, _)| all | mask)
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue(VecDeque::new()));
static CLOCK: OnceLock<Instant> = OnceLock::new();
static STARTED: OnceLock<()> = OnceLock::new();

fn now() -> f64 {
    CLOCK.get_or_init(Instant::now).elapsed().as_secs_f64()
}

static LAST: AtomicU32 = AtomicU32::new(0);

/// The buttons the FIFO holds right now, and those it held at the previous sample (so a
/// release can be logged as the FIFO's too).
pub fn sample() -> (u32, u32) {
    if STARTED.get().is_none() {
        return (0, 0);
    }
    let cur = QUEUE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .buttons_at(now());
    (cur, LAST.swap(cur, Ordering::Relaxed))
}

/// Starts the reader thread once if `NATIV64_INPUT_FIFO` is set.
pub fn start() {
    let Some(path) = std::env::var_os("NATIV64_INPUT_FIFO").filter(|p| !p.is_empty()) else {
        return;
    };
    STARTED.get_or_init(|| {
        CLOCK.get_or_init(Instant::now);
        std::thread::spawn(move || run(&path));
    });
}

fn run(path: &std::ffi::OsStr) {
    let mut cpath = path.as_bytes().to_vec();
    cpath.push(0);
    // SAFETY: a NUL-terminated path; EEXIST is fine.
    let made = unsafe { libc::mkfifo(cpath.as_ptr().cast(), 0o600) };
    if made != 0 && std::io::Error::last_os_error().kind() != std::io::ErrorKind::AlreadyExists {
        eprintln!(
            "nativ64: NATIV64_INPUT_FIFO: mkfifo {path:?}: {}",
            std::io::Error::last_os_error()
        );
        return;
    }
    // Read-write so the pipe never reports EOF when writers close.
    let mut file = match std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
    {
        Ok(f) => f,
        Err(e) => return eprintln!("nativ64: NATIV64_INPUT_FIFO: open {path:?}: {e}"),
    };
    eprintln!("nativ64: input FIFO {path:?} ready (lines: <mask hex>[+<seconds>] ...)");
    let (mut buf, mut pending) = ([0u8; 256], Vec::new());
    loop {
        match file.read(&mut buf) {
            Ok(0) => std::thread::sleep(std::time::Duration::from_millis(100)),
            Ok(n) => pending.extend_from_slice(&buf[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return eprintln!("nativ64: NATIV64_INPUT_FIFO: read: {e}"),
        }
        while let Some(i) = pending.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = pending.drain(..=i).collect();
            let line = String::from_utf8_lossy(&line);
            match parse_line(&line) {
                Ok(events) if !events.is_empty() => QUEUE
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(now(), &events),
                Ok(_) => {}
                Err(e) => eprintln!(
                    "nativ64: NATIV64_INPUT_FIFO: bad line {:?} ignored ({e})",
                    line.trim()
                ),
            }
        }
        if pending.len() > 4096 {
            pending.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_events() {
        assert_eq!(parse_line("8\n"), Ok(vec![(8, 0.3)]));
        assert_eq!(parse_line("0x10+1.5"), Ok(vec![(0x10, 1.5)]));
        assert_eq!(
            parse_line("8 4,4+1"),
            Ok(vec![(8, 0.3), (4, 0.3), (4, 1.0)])
        );
        assert_eq!(parse_line("  \n"), Ok(vec![]));
    }

    #[test]
    fn rejects_bad_lines() {
        for bad in ["zz", "8+x", "8+0", "8+-1", "8 q", "8+inf"] {
            assert!(parse_line(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn single_press_timing() {
        let mut q = Queue::default();
        q.push(10.0, &[(8, 0.3)]);
        assert_eq!(q.buttons_at(9.9), 0);
        assert_eq!(q.buttons_at(10.0), 8);
        assert_eq!(q.buttons_at(10.29), 8);
        assert_eq!(q.buttons_at(10.3), 0);
    }

    #[test]
    fn sequence_has_gaps() {
        let mut q = Queue::default();
        q.push(0.0, &[(8, 0.3), (4, 0.3)]);
        assert_eq!(q.buttons_at(0.1), 8);
        assert_eq!(q.buttons_at(0.4), 0);
        assert_eq!(q.buttons_at(0.65), 4);
        assert_eq!(q.buttons_at(1.0), 0);
    }

    #[test]
    fn later_lines_queue_after_pending() {
        let mut q = Queue::default();
        q.push(0.0, &[(8, 1.0)]);
        q.push(0.5, &[(4, 0.3)]);
        assert_eq!(q.buttons_at(0.9), 8);
        assert_eq!(q.buttons_at(1.1), 0);
        assert_eq!(q.buttons_at(1.4), 4);
        assert_eq!(q.buttons_at(1.7), 0);
        q.push(5.0, &[(2, 0.3)]);
        assert_eq!(q.buttons_at(5.0), 2);
    }
}
