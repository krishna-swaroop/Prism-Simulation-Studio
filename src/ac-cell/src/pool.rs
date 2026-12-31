//! The sweep's thread split, and maps over items on several threads.

/// Threads each frequency point's assembly may use (0: all), set while the
/// sweep runs its points in parallel.
static INNER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub(crate) fn inner_threads() -> usize {
    let all = std::thread::available_parallelism().map_or(1, usize::from);
    match INNER.load(std::sync::atomic::Ordering::Relaxed) {
        0 => all,
        n => n.min(all),
    }
}

/// Threads per frequency point at once, when the memory allows. Two threads
/// let tree-parallel sparse factorisations use all cores while halving the
/// sweep's concurrent solver workspaces.
pub const THREADS_PER_POINT: usize = 2;

/// How many frequency points of `n` to solve at once with `threads`
/// threads and `budget` bytes: as many as the budget holds at `bytes` per
/// point, at most `threads / THREADS_PER_POINT` and at least one. Each
/// point gets the leftover threads for assembly and tree-parallel sparse
/// solves.
#[must_use]
pub fn sweep_workers(n: usize, (threads, budget): (usize, u64), bytes: u64) -> usize {
    let threads = threads.max(1);
    let most = (threads / THREADS_PER_POINT).max(1);
    let hold = usize::try_from(budget / bytes.max(1)).unwrap_or(usize::MAX);
    let w = hold.min(most).min(n).max(1);
    INNER.store((threads / w).max(1), std::sync::atomic::Ordering::Relaxed);
    w
}

/// An item's bytes, released when dropped: at the item's end or while a
/// panic in it unwinds.
struct Held<'a, F: Fn(u64)>(&'a F, u64);

impl<F: Fn(u64)> Drop for Held<'_, F> {
    fn drop(&mut self) {
        (self.0)(self.1);
    }
}

/// `f` over `items` on up to `threads` threads, each item started only
/// while the items running hold at most `budget` bytes at their `bytes`
/// estimate (an item larger than the budget runs alone). Items start
/// largest first; the results come back in `items`' order, the same on
/// any thread count or budget.
pub(crate) fn par_map_within<T: Sync, R: Send>(
    items: &[T],
    bytes: &[u64],
    (threads, budget): (usize, u64),
    f: &(dyn Fn(&T) -> R + Sync),
) -> Vec<R> {
    use std::sync::{Condvar, Mutex};
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by_key(|&k| std::cmp::Reverse(bytes.get(k).copied().unwrap_or(0)));
    let threads = threads.clamp(1, items.len().max(1));
    // the next item in `order` to start, and the bytes the running hold
    let state = Mutex::new((0usize, 0u64));
    let freed = Condvar::new();
    let take = || -> Option<(usize, u64)> {
        let mut s = state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            let &k = order.get(s.0)?;
            let need = bytes.get(k).copied().unwrap_or(0);
            if s.1 == 0 || s.1.saturating_add(need) <= budget {
                s.0 += 1;
                s.1 = s.1.saturating_add(need);
                return Some((k, need));
            }
            s = freed
                .wait(s)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    };
    let done = |need: u64| {
        let mut s = state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        s.1 = s.1.saturating_sub(need);
        freed.notify_all();
    };
    let parts: Vec<Vec<(usize, R)>> = std::thread::scope(|sc| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                sc.spawn(|| {
                    let mut mine = Vec::new();
                    while let Some((k, need)) = take() {
                        // released even if `f` panics, so no thread waits
                        // forever on bytes that will never be freed
                        let _held = Held(&done, need);
                        mine.push((k, f(&items[k])));
                    }
                    mine
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
            .collect()
    });
    let mut all: Vec<(usize, R)> = parts.into_iter().flatten().collect();
    all.sort_unstable_by_key(|e| e.0);
    all.into_iter().map(|e| e.1).collect()
}

/// `items.iter().map(f).collect()` on the machine's threads, for a few
/// items of very different cost: each thread takes the next item from a
/// shared counter. Results come back in item order, each computed by the
/// same code as a serial loop, so the output does not depend on the thread
/// count.
pub fn par_map_items<T: Sync, R: Send>(
    items: &[T],
    threads: usize,
    f: &(dyn Fn(&T) -> R + Sync),
) -> Vec<R> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let threads = threads.min(items.len());
    if threads <= 1 {
        return items.iter().map(f).collect();
    }
    let next = AtomicUsize::new(0);
    let parts: Vec<Vec<(usize, R)>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(item) = items.get(i) else { break };
                        mine.push((i, f(item)));
                    }
                    mine
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
            .collect()
    });
    let mut all: Vec<(usize, R)> = parts.into_iter().flatten().collect();
    all.sort_unstable_by_key(|(i, _)| *i);
    all.into_iter().map(|(_, r)| r).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[test]
    fn items_within_the_budget_and_in_order() {
        let items: Vec<u64> = vec![5, 1, 8, 3, 3, 12, 2];
        let (running, most) = (AtomicU64::new(0), AtomicU64::new(0));
        let out = par_map_within(&items, &items, (4, 10), &|&b| {
            let now = running.fetch_add(b, Ordering::SeqCst) + b;
            // the 12 counted as 10: it runs alone, so it never shows above
            most.fetch_max(if b == 12 { now - 2 } else { now }, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(5));
            running.fetch_sub(b, Ordering::SeqCst);
            b * 2
        });
        assert_eq!(out, vec![10, 2, 16, 6, 6, 24, 4]);
        assert!(most.load(Ordering::SeqCst) <= 10);
    }

    #[test]
    fn a_panicking_item_does_not_hang_the_others() {
        // each item fills the budget: without the release the second thread
        // would wait forever for the panicked item's bytes
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let items: Vec<u64> = vec![10, 10, 10];
            let r = std::panic::catch_unwind(|| {
                par_map_within(&items, &items, (2, 10), &|&b| {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    if b == 10 {
                        panic!("item fails");
                    }
                    b
                })
            });
            let _ = tx.send(r.is_err());
        });
        let failed = rx.recv_timeout(std::time::Duration::from_secs(20));
        assert_eq!(failed, Ok(true), "the pool hung or swallowed the panic");
    }

    #[test]
    fn sweep_workers_caps_concurrency_by_threads_per_point_and_budget() {
        // 10 threads with plenty of memory: at most 10 / THREADS_PER_POINT = 5 workers
        assert_eq!(sweep_workers(160, (10, 8 << 30), 256 << 20), 5);
        // Tight memory budget caps workers further, down to 1
        assert_eq!(sweep_workers(160, (10, 1 << 30), 400 << 20), 2);
        assert_eq!(sweep_workers(160, (10, 100 << 20), 400 << 20), 1);
        // Single thread or fewer frequencies than workers
        assert_eq!(sweep_workers(3, (10, 8 << 30), 1 << 20), 3);
        assert_eq!(sweep_workers(160, (1, 8 << 30), 1 << 20), 1);
    }
}
