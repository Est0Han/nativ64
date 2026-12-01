//! The GPU thread (docs/gpu.md, "Asynchronous queue"): the title's threads hand submissions,
//! presents and queue signals over and return; one thread replays them in order on the
//! backend, each completed on the GPU before the next, so a fence moves only once the work
//! before it is done. `NATIV64_GPU_SYNC=1` (and unit tests) run them on the calling thread.

use crate::d3d12::command::{Command, Rect};
use crate::d3d12::fence;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Once, OnceLock};

/// What the GPU thread runs.
pub enum Work {
    /// A submission's recorded lists, and the upload memory their commands point into (the
    /// lists may be reset at once, so the submission owns it until replayed).
    Execute(Vec<Vec<Command>>, Vec<Arc<[u8]>>),
    /// `PresentX` planes.
    Present(Vec<(usize, Option<Rect>)>),
    /// A queue `Signal`: the fence object (referenced while queued) and its new value.
    Signal(usize, u64),
}

/// The most items queued at once: a submitting thread waits past it.
const MAX_QUEUED: usize = 256;

struct State<W> {
    items: VecDeque<W>,
    /// Presents queued or running.
    presents: usize,
    /// Items pushed and items run so far: `drain` waits for a count, not for an empty queue,
    /// which other threads may keep filling.
    pushed: u64,
    done: u64,
}

/// A FIFO of work served by one thread, with back-pressure on presents (`frames` at most in
/// flight) and on its length.
pub(crate) struct Fifo<W> {
    state: Mutex<State<W>>,
    cv: Condvar,
    frames: fn() -> usize,
    is_present: fn(&W) -> bool,
}

impl<W> Fifo<W> {
    pub(crate) const fn new(frames: fn() -> usize, is_present: fn(&W) -> bool) -> Self {
        Fifo {
            state: Mutex::new(State {
                items: VecDeque::new(),
                presents: 0,
                pushed: 0,
                done: 0,
            }),
            cv: Condvar::new(),
            frames,
            is_present,
        }
    }

    fn lock(&self) -> MutexGuard<'_, State<W>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn wait<'a>(&self, s: MutexGuard<'a, State<W>>) -> MutexGuard<'a, State<W>> {
        self.cv.wait(s).unwrap_or_else(|e| e.into_inner())
    }

    /// Queues `w`, first waiting while the queue is full or, for a present, while `frames`
    /// presents are in flight.
    pub(crate) fn push(&self, w: W) {
        let present = (self.is_present)(&w);
        let frames = (self.frames)().max(1);
        let mut s = self.lock();
        // blocked on the GPU thread: its compiles and imports now hold the title up
        let mut held = None;
        while s.items.len() >= MAX_QUEUED || (present && s.presents >= frames) {
            held.get_or_insert_with(nativ64::stall::waiting);
            s = self.wait(s);
        }
        drop(held);
        if present {
            s.presents += 1;
        }
        s.items.push_back(w);
        s.pushed += 1;
        self.cv.notify_all();
    }

    /// Waits until every item pushed before the call has run (not for later ones).
    pub(crate) fn drain(&self) {
        let mut s = self.lock();
        let target = s.pushed;
        let mut held = None;
        while s.done < target {
            held.get_or_insert_with(nativ64::stall::waiting);
            s = self.wait(s);
        }
    }

    /// Runs the next item (waiting for one) with `run`: false when it panicked (the item is
    /// counted as done; the caller decides, the GPU thread aborts).
    pub(crate) fn serve_one(&self, run: &mut impl FnMut(W)) -> bool {
        let w = {
            let mut s = self.lock();
            loop {
                if let Some(w) = s.items.pop_front() {
                    break w;
                }
                s = self.wait(s);
            }
        };
        let present = (self.is_present)(&w);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(w)));
        let mut s = self.lock();
        s.done += 1;
        if present {
            s.presents -= 1;
        }
        self.cv.notify_all();
        r.is_ok()
    }
}

fn frames() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("NATIV64_GPU_FRAMES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2)
    })
}

static FIFO: Fifo<Work> = Fifo::new(frames, |w| matches!(w, Work::Present(_)));

/// The queue, its thread started at first use; None when items run on the caller.
fn fifo() -> Option<&'static Fifo<Work>> {
    static SYNC: OnceLock<bool> = OnceLock::new();
    let sync = *SYNC
        .get_or_init(|| cfg!(test) || std::env::var("NATIV64_GPU_SYNC").is_ok_and(|v| v != "0"));
    if sync {
        return None;
    }
    static START: Once = Once::new();
    START.call_once(|| {
        let spawned = std::thread::Builder::new()
            .name("nativ64-gpu".into())
            .spawn(|| loop {
                // idempotent: marks this thread's compiles and imports as the GPU thread's
                nativ64::stall::mark_gpu_thread();
                if !FIFO.serve_one(&mut run) {
                    // Going on would let the signals after the lost item advance fences over
                    // work that never ran: the title would read results that are not there.
                    eprintln!("nativ64-gpu: a GPU thread item panicked; aborting");
                    std::process::abort();
                }
            });
        if let Err(e) = spawned {
            panic!("nativ64-gpu: no GPU thread: {e}");
        }
    });
    Some(&FIFO)
}

fn run(w: Work) {
    match w {
        Work::Execute(lists, _keep) => super::with(|b| {
            // under the backend's lock, before it replays (its queue idle), on any backend:
            // the null one too, or the registry grows unbounded on headless runs
            crate::d3d12::descriptor::sweep();
            b.execute(&lists)
        }),
        Work::Present(planes) => super::with(|b| b.present(&planes)),
        Work::Signal(f, value) => {
            let f = f as *mut c_void;
            // SAFETY: a fence object, referenced by `signal` until now.
            unsafe {
                fence::set(f, value);
                fence::unhold(f);
            }
        }
    }
}

fn submit(w: Work) {
    match fifo() {
        Some(q) => q.push(w),
        None => run(w),
    }
}

/// Replays `lists` after the earlier work.
///
/// `keep` is the upload memory the commands point into: it is freed once they are replayed.
pub fn execute(lists: Vec<Vec<Command>>, keep: Vec<Arc<[u8]>>) {
    submit(Work::Execute(lists, keep));
}

/// Shows `planes` after the earlier work.
pub fn present(planes: Vec<(usize, Option<Rect>)>) {
    submit(Work::Present(planes));
}

/// Moves `fence` to `value` once the earlier work is complete.
///
/// # Safety
/// `fence` is a live fence object of ours.
pub unsafe fn signal(fence: *mut c_void, value: u64) {
    fence::hold(fence);
    submit(Work::Signal(fence as usize, value));
}

/// Waits until every item submitted before the call has completed.
pub fn drain() {
    if let Some(q) = fifo() {
        q.drain();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    /// Items are `(id, present)`.
    fn fifo(frames: fn() -> usize) -> Arc<Fifo<(u32, bool)>> {
        Arc::new(Fifo::new(frames, |w: &(u32, bool)| w.1))
    }

    #[test]
    fn items_run_in_order_and_drain_waits_for_the_last() {
        let q = fifo(|| 2);
        let done = Arc::new(Mutex::new(Vec::new()));
        let server = {
            let (q, done) = (q.clone(), done.clone());
            std::thread::spawn(move || {
                for _ in 0..5 {
                    q.serve_one(&mut |(id, _)| {
                        std::thread::sleep(Duration::from_millis(5));
                        done.lock().unwrap().push(id);
                    });
                }
            })
        };
        for id in 0..5 {
            q.push((id, false));
        }
        q.drain();
        assert_eq!(*done.lock().unwrap(), vec![0, 1, 2, 3, 4]);
        server.join().unwrap();
    }

    #[test]
    fn drain_does_not_wait_for_items_pushed_after_it() {
        let q = fifo(|| 2);
        q.push((0, false));
        let drained = Arc::new(AtomicUsize::new(0));
        let drainer = {
            let (q, drained) = (q.clone(), drained.clone());
            std::thread::spawn(move || {
                q.drain();
                drained.store(1, Ordering::SeqCst);
            })
        };
        std::thread::sleep(Duration::from_millis(20));
        // the queue never empties: one more item comes in before each one runs
        for id in 1..4 {
            q.push((id, false));
            q.serve_one(&mut |_| {});
        }
        drainer.join().unwrap();
        assert_eq!(drained.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_present_waits_while_the_frames_in_flight_are_queued() {
        let q = fifo(|| 1);
        q.push((0, true));
        let pushed = Arc::new(AtomicUsize::new(0));
        let pusher = {
            let (q, pushed) = (q.clone(), pushed.clone());
            std::thread::spawn(move || {
                // not a present: queued at once
                q.push((1, false));
                pushed.fetch_add(1, Ordering::SeqCst);
                q.push((2, true));
                pushed.fetch_add(1, Ordering::SeqCst);
            })
        };
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(pushed.load(Ordering::SeqCst), 1, "the second present waits");
        let mut seen = Vec::new();
        q.serve_one(&mut |(id, _)| seen.push(id));
        pusher.join().unwrap();
        assert_eq!(pushed.load(Ordering::SeqCst), 2);
        for _ in 0..2 {
            q.serve_one(&mut |(id, _)| seen.push(id));
        }
        assert_eq!(seen, vec![0, 1, 2]);
    }

    #[test]
    fn a_panicking_item_is_reported_to_the_caller_that_aborts() {
        let q = fifo(|| 1);
        q.push((0, true));
        q.push((1, false));
        let mut seen = Vec::new();
        assert!(
            !q.serve_one(&mut |_| panic!("item")),
            "the panic is reported"
        );
        assert!(q.serve_one(&mut |(id, _)| seen.push(id)));
        q.drain();
        assert_eq!(seen, vec![1]);
        // the panicked present no longer counts as in flight: another one is queued at once
        q.push((2, true));
        q.serve_one(&mut |(id, _)| seen.push(id));
        assert_eq!(seen, vec![1, 2]);
    }
}
