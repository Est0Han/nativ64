//! Host stalls: work of our own that holds the title up (compiling a submission's pipelines,
//! importing its memory), which the hardware it was made for does not have. Only that work is
//! marked ([`busy`]), never a wait for the GPU: a title bound by it keeps its sleeps.
//!
//! A title's hang detector counts one-second sleeps without progress and stops the process
//! after enough of them, and forgives a sleep that overran by far (the process was held up as
//! a whole, e.g. suspended). A host stall is reported to it that way: a one-second `Sleep`
//! overlapping marked work that lasts half a second or more returns after more than two
//! seconds, and so does one during which shorter pieces of it took that long in all (traced).
//! `NATIV64_STALL_SHIM=0` turns this off.
//!
//! Work marked on the GPU thread ([`mark_gpu_thread`]) holds the title up only while a title
//! thread is blocked on that thread ([`waiting`]): the title otherwise runs on, and its
//! sleeps are not stretched for work it does not wait for.

use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

/// Marked work shorter than this, alone or in all during a sleep, is not a stall.
const STALL: Duration = Duration::from_millis(500);
/// How much past twice its duration a stretched sleep returns.
const MARGIN: Duration = Duration::from_millis(100);

/// Whether the stretching is on, from the value of `NATIV64_STALL_SHIM`: only `0` turns it off.
fn enabled(value: Option<&str>) -> bool {
    value != Some("0")
}

/// The stalls of the process.
static STALLS: Stalls = Stalls::new();

struct Stalls {
    /// One lock, so that a reader never sees a call both in progress and ended.
    state: Mutex<State>,
    /// Sleeps stretched for the calls they overlapped adding up to a stall.
    summed: AtomicU64,
}

/// A busy period runs from the start of a call made while none was in progress until no call
/// is: calls that overlap, on any threads, count their time once.
/// Times are milliseconds since `now`'s first call, plus one.
struct State {
    /// Calls in progress on title threads.
    calls: u32,
    /// Calls in progress on the GPU thread: a stall only while `waiters` is not 0.
    deferred: u32,
    /// Title threads blocked on the GPU thread.
    waiters: u32,
    /// When the current busy period began (meaningful while `calls` is not 0).
    since: u64,
    /// When the last stall ended, 0 when there was none.
    ended: u64,
    /// The milliseconds of all the busy periods that ended.
    total: u64,
}

fn now() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1
}

impl State {
    /// Whether the title is held up now.
    fn active(&self) -> bool {
        self.calls != 0 || (self.deferred != 0 && self.waiters != 0)
    }

    /// Applies `change`, opening or closing the busy period if it flips `active`.
    fn change(&mut self, at: u64, change: impl FnOnce(&mut State)) {
        let before = self.active();
        change(self);
        match (before, self.active()) {
            (false, true) => self.since = at,
            (true, false) => {
                let took = at.saturating_sub(self.since);
                self.total += took;
                if took >= STALL.as_millis() as u64 {
                    self.ended = at;
                }
            }
            _ => {}
        }
    }

    #[cfg(test)]
    fn begin(&mut self, at: u64) {
        self.change(at, |s| s.calls += 1);
    }

    #[cfg(test)]
    fn end(&mut self, at: u64) {
        self.change(at, |s| s.calls -= 1);
    }

    /// Whether a stall ended at or after `from`, or one is in progress at `at`.
    fn overlap(&self, from: u64, at: u64) -> bool {
        (self.active() && at.saturating_sub(self.since) >= STALL.as_millis() as u64)
            || (self.ended != 0 && self.ended >= from)
    }

    /// The milliseconds spent in calls up to `at`.
    fn spent(&self, at: u64) -> u64 {
        let running = if self.active() {
            at.saturating_sub(self.since)
        } else {
            0
        };
        self.total + running
    }
}

impl Stalls {
    const fn new() -> Self {
        Stalls {
            state: Mutex::new(State {
                calls: 0,
                deferred: 0,
                waiters: 0,
                since: 0,
                ended: 0,
                total: 0,
            }),
            summed: AtomicU64::new(0),
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    // the clock is read under the lock, so that the times follow the order of the changes
    fn busy(&self, deferred: bool) -> Busy<'_> {
        self.state().change(now(), |s| {
            if deferred {
                s.deferred += 1
            } else {
                s.calls += 1
            }
        });
        Busy {
            stalls: self,
            deferred,
        }
    }

    fn waiting(&self) -> Waiting<'_> {
        self.state().change(now(), |s| s.waiters += 1);
        Waiting { stalls: self }
    }

    /// The time, and the milliseconds spent in calls up to it.
    fn spent(&self) -> (u64, u64) {
        let state = self.state();
        let at = now();
        (at, state.spent(at))
    }

    fn sleep(&self, duration: Duration) {
        let start = Instant::now();
        let (from, before) = self.spent();
        thread::sleep(duration);
        let (at, spent, overlap) = {
            let state = self.state();
            let at = now();
            (
                at,
                state.spent(at).saturating_sub(before),
                state.overlap(from, at),
            )
        };
        let stretch = if overlap {
            true
        } else if spent >= STALL.as_millis() as u64 {
            // many short calls: the title is as held up as by one long one
            let n = self.summed.fetch_add(1, SeqCst) + 1;
            if n <= 5 || n.is_multiple_of(30) {
                eprintln!(
                    "nativ64: stall shim: compiles and imports took {spent} of {} ms of a \
                     sleep, stretched ({n} so far)",
                    at - from
                );
            }
            true
        } else {
            false
        };
        if stretch {
            thread::sleep((duration * 2 + MARGIN).saturating_sub(start.elapsed()));
        }
    }
}

/// Host work that may stall the title, in progress until it drops.
pub struct Busy<'a> {
    stalls: &'a Stalls,
    deferred: bool,
}

impl Drop for Busy<'_> {
    fn drop(&mut self) {
        let mut state = self.stalls.state();
        let deferred = self.deferred;
        state.change(now(), |s| {
            if deferred {
                s.deferred -= 1
            } else {
                s.calls -= 1
            }
        });
    }
}

/// A title thread blocked on the GPU thread, until it drops.
pub struct Waiting<'a> {
    stalls: &'a Stalls,
}

impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        self.stalls.state().change(now(), |s| s.waiters -= 1);
    }
}

thread_local! {
    static GPU_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Declares the calling thread the GPU thread: what it marks with [`busy`] holds the title up
/// only while a title thread is [`waiting`] for it.
pub fn mark_gpu_thread() {
    GPU_THREAD.with(|g| g.set(true));
}

/// A title thread is about to block on the GPU thread (a full queue, a drain), until the guard
/// drops: marked work on the GPU thread counts as a stall meanwhile. Not for any other wait.
pub fn waiting() -> Waiting<'static> {
    STALLS.waiting()
}

/// Marks host work that holds the title up, until the guard drops. Not for waits on the GPU,
/// nor for anything a title bound by it does all the time.
pub fn busy() -> Busy<'static> {
    STALLS.busy(GPU_THREAD.with(std::cell::Cell::get))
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
        let mut state = Stalls::new().state.into_inner().unwrap();
        assert!(!state.overlap(1, 10 * min));
        state.begin(1000);
        assert!(!state.overlap(1000, 1000 + min - 1));
        assert!(state.overlap(1000, 1000 + min));
        state.end(1000 + min - 1);
        assert!(!state.overlap(1000, 6000));
        state.begin(5000 - min);
        state.end(5000);
        assert!(state.overlap(4999, 6000));
        assert!(state.overlap(5000, 6000));
        assert!(!state.overlap(5001, 6001));
    }

    #[test]
    fn overlapping_calls_count_their_time_once_up_to_the_last_end() {
        let mut state = Stalls::new().state.into_inner().unwrap();
        // B starts during A and outlives it: its tail counts
        state.begin(100);
        state.begin(200);
        state.end(300);
        assert_eq!(state.spent(450), 350);
        state.end(500);
        assert_eq!(state.spent(900), 400);
        // together they were a stall, ended with the last one
        state.begin(1000);
        state.begin(1300);
        state.end(1400);
        state.end(1600);
        assert!(state.overlap(1600, 1700));
        assert_eq!(state.spent(1700), 1000);
    }

    #[test]
    fn a_reader_never_counts_a_call_twice() {
        let stalls = Stalls::new();
        let (start, from) = (Instant::now(), now());
        thread::scope(|s| {
            let calls: Vec<_> = (0..2)
                .map(|_| {
                    s.spawn(|| {
                        while start.elapsed() < NAP * 4 {
                            let _busy = stalls.busy(false);
                            thread::sleep(Duration::from_millis(1));
                        }
                    })
                })
                .collect();
            let mut last = 0;
            while !calls.iter().all(|c| c.is_finished()) {
                let (at, spent) = stalls.spent();
                assert!(spent >= last, "{spent} after {last}");
                assert!(spent <= at - from, "{spent} in {} ms", at - from);
                last = spent;
            }
        });
    }

    #[test]
    fn a_sleep_without_a_stall_keeps_its_duration() {
        let stalls = Stalls::new();
        assert!(timed(&stalls) < NAP * 2);
        // a short call is not a stall, during the sleep or before it
        drop(stalls.busy(false));
        let _short = stalls.busy(false);
        assert!(timed(&stalls) < NAP * 2);
    }

    #[test]
    fn a_sleep_during_a_stall_runs_past_twice_its_duration() {
        let stalls = Stalls::new();
        let busy = stalls.busy(false);
        thread::sleep(STALL);
        assert!(timed(&stalls) >= NAP * 2 + MARGIN);
        drop(busy);
    }

    #[test]
    fn a_stall_ending_inside_a_sleep_stretches_it() {
        let stalls = Stalls::new();
        let busy = stalls.busy(false);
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
    fn short_calls_that_add_up_to_a_stall_stretch_the_sleep() {
        let stalls = Stalls::new();
        let nap = STALL * 2;
        let t = Instant::now();
        thread::scope(|s| {
            let sleeper = s.spawn(|| stalls.sleep(nap));
            for _ in 0..4 {
                let _busy = stalls.busy(false);
                thread::sleep(STALL * 2 / 5);
            }
            sleeper.join().unwrap();
        });
        assert!(t.elapsed() >= nap * 2 + MARGIN);
        assert_eq!(stalls.summed.load(SeqCst), 1);
        // the calls before a sleep do not count in it
        let t = Instant::now();
        stalls.sleep(NAP);
        assert!(t.elapsed() < NAP * 2);
        assert!(stalls.spent().1 >= 4 * (STALL * 2 / 5).as_millis() as u64);
    }

    #[test]
    fn work_on_the_gpu_thread_stalls_only_while_a_title_thread_waits() {
        let stalls = Stalls::new();
        let busy = stalls.busy(true);
        thread::sleep(STALL);
        // nobody waits for it: the sleep keeps its duration
        assert!(timed(&stalls) < NAP * 2);
        assert_eq!(stalls.spent().1, 0);
        let waiting = stalls.waiting();
        thread::sleep(STALL);
        assert!(timed(&stalls) >= NAP * 2 + MARGIN);
        assert!(stalls.spent().1 >= STALL.as_millis() as u64);
        drop(waiting);
        // the wait ended with the work still going on: ordinary again
        assert!(!stalls.state().active());
        thread::sleep(STALL / 2);
        assert!(timed(&stalls) < NAP * 2);
        drop(busy);
    }

    #[test]
    fn a_nested_call_leaves_the_older_one_in_progress() {
        let stalls = Stalls::new();
        let outer = stalls.busy(false);
        thread::sleep(STALL);
        drop(stalls.busy(false));
        assert!(stalls.state().overlap(now() + 1, now()));
        drop(outer);
        assert!(!stalls.state().overlap(now() + 1, now()));
    }

    #[test]
    fn a_gpu_bound_frame_rhythm_keeps_the_sleeps() {
        let stalls = Stalls::new();
        let nap = STALL * 2;
        let done = std::sync::atomic::AtomicBool::new(false);
        thread::scope(|s| {
            // frames that wait for the GPU most of the time, with a little marked work
            s.spawn(|| {
                while !done.load(SeqCst) {
                    let busy = stalls.busy(false);
                    thread::sleep(Duration::from_millis(2));
                    drop(busy);
                    thread::sleep(Duration::from_millis(60));
                }
            });
            let t = Instant::now();
            stalls.sleep(nap);
            let took = t.elapsed();
            done.store(true, SeqCst);
            assert!(took < nap * 2, "{took:?}");
        });
        assert_eq!(stalls.summed.load(SeqCst), 0);
    }
}
