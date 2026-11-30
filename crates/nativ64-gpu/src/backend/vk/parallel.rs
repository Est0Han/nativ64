//! Runs independent jobs of one submission on a few threads (the pipeline compiles).

use nativ64::handles::{process_processors, unpin_current_thread};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Stack of a worker: a shader translation recurses over the program.
const STACK: usize = 16 << 20;

/// The threads a batch may use: all the process's processors but two, which stay for the
/// title. Not what the calling thread may use: the title pins its threads.
pub(super) fn workers() -> usize {
    (process_processors().count_ones() as usize)
        .saturating_sub(2)
        .max(1)
}

/// `f` over `jobs` on at most `workers` threads, the caller's included; the results in the
/// jobs' order. Returns when all are done; a worker that cannot start leaves its share to the
/// others, and a panic of `f` reaches the caller.
pub(super) fn map<T: Sync, R: Send>(
    jobs: &[T],
    workers: usize,
    f: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let drain = || {
        let mut done = Vec::new();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some(job) = jobs.get(i) else { break done };
            done.push((i, f(job)));
        }
    };
    let mut done = std::thread::scope(|s| {
        let others: Vec<_> = (1..workers.min(jobs.len()))
            .filter_map(|_| {
                std::thread::Builder::new()
                    .name("nativ64-compile".into())
                    .stack_size(STACK)
                    .spawn_scoped(s, || {
                        unpin_current_thread();
                        drain()
                    })
                    .ok()
            })
            .collect();
        let mut done = drain();
        for t in others {
            match t.join() {
                Ok(more) => done.extend(more),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        done
    });
    done.sort_unstable_by_key(|d| d.0);
    done.into_iter().map(|d| d.1).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    #[test]
    fn results_keep_the_order_of_the_jobs() {
        let jobs: Vec<u32> = (0..200).collect();
        for n in [1, 3, 64] {
            let out = map(&jobs, n, |&j| j * 2);
            assert_eq!(out, jobs.iter().map(|j| j * 2).collect::<Vec<_>>());
        }
        assert!(map(&[] as &[u32], 4, |&j| j).is_empty());
    }

    #[test]
    fn workers_of_a_pinned_caller_run_on_every_processor_of_the_process() {
        let all = process_processors().count_ones() as i32;
        let allowed = || {
            // SAFETY: a zeroed set the call fills, with its size.
            unsafe {
                let mut set: libc::cpu_set_t = std::mem::zeroed();
                assert_eq!(libc::sched_getaffinity(0, size_of_val(&set), &mut set), 0);
                libc::CPU_COUNT(&set)
            }
        };
        // a thread of its own, so that the pin dies with it
        std::thread::spawn(move || {
            let first = process_processors().trailing_zeros() as usize;
            // SAFETY: as above; `first` is below `CPU_SETSIZE`.
            unsafe {
                let mut set: libc::cpu_set_t = std::mem::zeroed();
                libc::CPU_SET(first, &mut set);
                assert_eq!(libc::sched_setaffinity(0, size_of_val(&set), &set), 0);
            }
            let caller = std::thread::current().id();
            let barrier = Barrier::new(2);
            let seen = map(&[(); 2], 2, |()| {
                barrier.wait();
                (std::thread::current().id() == caller, allowed())
            });
            for (is_caller, n) in seen {
                assert_eq!(n, if is_caller { 1 } else { all });
            }
        })
        .join()
        .unwrap();
    }

    #[test]
    fn jobs_run_at_the_same_time_up_to_the_bound() {
        // every job waits for the three others of its round: a serial run would never return
        let barrier = Barrier::new(4);
        let running = AtomicUsize::new(0);
        let most = AtomicUsize::new(0);
        map(&[(); 12], 4, |()| {
            let now = running.fetch_add(1, Ordering::SeqCst) + 1;
            most.fetch_max(now, Ordering::SeqCst);
            barrier.wait();
            running.fetch_sub(1, Ordering::SeqCst);
        });
        assert_eq!(most.load(Ordering::SeqCst), 4);
    }
}
