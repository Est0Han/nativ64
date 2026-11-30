//! Host stalls: long calls of our own that hold the title up (a submission compiling its
//! pipelines or importing its memory), which the hardware it was made for does not have.
//!
//! A title's hang detector counts one-second sleeps without progress and stops the process
//! after enough of them, and forgives a sleep that overran by far (the process was held up as
//! a whole, e.g. suspended). A host stall is reported to it that way: a one-second `Sleep`
//! overlapping one returns after more than two seconds. `NATIV64_STALL_SHIM=0` turns this off.

use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
use std::sync::OnceLock;
use std::thread;
use std::time::{Duration, Instant};

/// A call shorter than this is ordinary work, not a stall.
const STALL: Duration = Duration::from_millis(500);
/// How much past twice its duration a stretched sleep returns.
const MARGIN: Duration = Duration::from_millis(100);

/// Whether the stretching is on, from the value of `NATIV64_STALL_SHIM`: only `0` turns it off.
fn enabled(value: Option<&str>) -> bool {
    value != Some("0")
}

/// The stalls of the process.
static STALLS: Stalls = Stalls::new();

/// Times are milliseconds since `now`'s first call, plus one: 0 means none.
struct Stalls {
    /// When the oldest call in progress began.
    since: AtomicU64,
    /// When the last stall ended.
    ended: AtomicU64,
}

fn now() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1
}

impl Stalls {
    const fn new() -> Self {
        Stalls {
            since: AtomicU64::new(0),
            ended: AtomicU64::new(0),
        }
    }

    fn busy(&self) -> Busy<'_> {
        let start = now();
        // a call made while another is in progress leaves the older start
        let first = self
            .since
            .compare_exchange(0, start, SeqCst, SeqCst)
            .is_ok();
        Busy {
            stalls: self,
            start,
            first,
        }
    }

    /// Whether a stall ended at or after `from`, or one is in progress at `at`.
    fn overlap(&self, from: u64, at: u64) -> bool {
        let since = self.since.load(SeqCst);
        let ended = self.ended.load(SeqCst);
        (since != 0 && at.saturating_sub(since) >= STALL.as_millis() as u64)
            || (ended != 0 && ended >= from)
    }

    fn sleep(&self, duration: Duration) {
        let (from, start) = (now(), Instant::now());
        thread::sleep(duration);
        if self.overlap(from, now()) {
            thread::sleep((duration * 2 + MARGIN).saturating_sub(start.elapsed()));
        }
    }
}

/// A host call that may stall the title, in progress until it drops.
pub struct Busy<'a> {
    stalls: &'a Stalls,
    start: u64,
    first: bool,
}

impl Drop for Busy<'_> {
    fn drop(&mut self) {
        let end = now();
        // `ended` first: a sleeper never sees neither
        if end - self.start >= STALL.as_millis() as u64 {
            self.stalls.ended.store(end, SeqCst);
        }
        if self.first {
            self.stalls.since.store(0, SeqCst);
        }
    }
}

/// Marks a host call during which the title may be held up, until the guard drops.
pub fn busy() -> Busy<'static> {
    STALLS.busy()
}

/// `thread::sleep(duration)`, stretched past twice `duration` when a stall overlaps it.
pub(crate) fn sleep(duration: Duration) {
    static ON: OnceLock<bool> = OnceLock::new();
    if *ON.get_or_init(|| enabled(std::env::var("NATIV64_STALL_SHIM").ok().as_deref())) {
        STALLS.sleep(duration)
    } else {
        thread::sleep(duration)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NAP: Duration = Duration::from_millis(50);

    fn timed(stalls: &Stalls) -> Duration {
        let t = Instant::now();
        stalls.sleep(NAP);
        t.elapsed()
    }

    #[test]
    fn only_zero_turns_the_shim_off() {
        assert!(enabled(None));
        assert!(enabled(Some("1")));
        assert!(!enabled(Some("0")));
    }

    #[test]
    fn overlap_needs_a_long_call_in_progress_or_one_ended_in_the_sleep() {
        let min = STALL.as_millis() as u64;
        let stalls = Stalls::new();
        assert!(!stalls.overlap(1, 10 * min));
        stalls.since.store(1000, SeqCst);
        assert!(!stalls.overlap(1000, 1000 + min - 1));
        assert!(stalls.overlap(1000, 1000 + min));
        stalls.since.store(0, SeqCst);
        stalls.ended.store(5000, SeqCst);
        assert!(stalls.overlap(4999, 6000));
        assert!(stalls.overlap(5000, 6000));
        assert!(!stalls.overlap(5001, 6001));
    }

    #[test]
    fn a_sleep_without_a_stall_keeps_its_duration() {
        let stalls = Stalls::new();
        assert!(timed(&stalls) < NAP * 2);
        // a short call is not a stall, during the sleep or before it
        drop(stalls.busy());
        let _short = stalls.busy();
        assert!(timed(&stalls) < NAP * 2);
    }

    #[test]
    fn a_sleep_during_a_stall_runs_past_twice_its_duration() {
        let stalls = Stalls::new();
        let busy = stalls.busy();
        thread::sleep(STALL);
        assert!(timed(&stalls) >= NAP * 2 + MARGIN);
        drop(busy);
    }

    #[test]
    fn a_stall_ending_inside_a_sleep_stretches_it() {
        let stalls = Stalls::new();
        let busy = stalls.busy();
        thread::sleep(STALL);
        let t = Instant::now();
        thread::scope(|s| {
            let sleeper = s.spawn(|| stalls.sleep(NAP * 4));
            thread::sleep(NAP);
            drop(busy);
            sleeper.join().unwrap();
        });
        assert!(t.elapsed() >= NAP * 8 + MARGIN);
        // once it is past, sleeps are ordinary again
        thread::sleep(NAP);
        assert!(timed(&stalls) < NAP * 2);
    }

    #[test]
    fn a_nested_call_leaves_the_older_one_in_progress() {
        let stalls = Stalls::new();
        let outer = stalls.busy();
        thread::sleep(STALL);
        drop(stalls.busy());
        assert!(stalls.overlap(now() + 1, now()));
        drop(outer);
        assert!(!stalls.overlap(now() + 1, now()));
    }
}
