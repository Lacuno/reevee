//! Work on all cores whose result does not depend on how many there are.
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering::Relaxed},
};

fn core_count() -> usize {
    std::thread::available_parallelism().map_or(8, |count| count.get())
}

/// How many times the work on a list is halved between cores (2^this parts).
pub(super) fn part_halvings_for(list_length: usize) -> u32 {
    const LEAST_LENGTH_TO_SPLIT: usize = 1 << 15;
    if list_length < LEAST_LENGTH_TO_SPLIT {
        0
    } else {
        core_count().ilog2() + 1
    }
}

/// `make_result` for 0..count, the results in this order.
pub(super) fn compute_in_order<T: Send + Clone>(
    result_count: usize,
    empty_result: T,
    make_result: impl Fn(usize) -> T + Sync,
) -> Vec<T> {
    const LEAST_COUNT_TO_SPLIT: usize = 1 << 14;
    if result_count < LEAST_COUNT_TO_SPLIT {
        return (0..result_count).map(make_result).collect();
    }
    let mut results = vec![empty_result; result_count];
    let part_length = result_count.div_ceil(core_count());
    std::thread::scope(|scope| {
        for (part_index, results) in results.chunks_mut(part_length).enumerate() {
            let make_result = &make_result;
            scope.spawn(move || {
                for (index_in_part, result) in results.iter_mut().enumerate() {
                    *result = make_result(part_index * part_length + index_in_part);
                }
            });
        }
    });
    results
}

/// `make_results` for 0..count, `step` numbers at a time; each adds to the results, which come in no fixed order. `make_results` also
/// gets an empty stack to work with.
pub(super) fn compute_in_any_order<T: Send>(
    result_count: usize,
    indices_per_take: usize,
    make_results: impl Fn(usize, &mut Vec<usize>, &mut Vec<T>) + Sync,
) -> Vec<T> {
    let (next_index, results_of_all) = (AtomicUsize::new(0), Mutex::new(Vec::new()));
    let work_on_parts = || {
        let (mut stack, mut results) = (Vec::with_capacity(64), Vec::new());
        loop {
            let first_index = next_index.fetch_add(indices_per_take, Relaxed);
            if first_index >= result_count {
                results_of_all.lock().unwrap().append(&mut results);
                return;
            }
            (first_index..(first_index + indices_per_take).min(result_count))
                .for_each(|index| make_results(index, &mut stack, &mut results));
        }
    };
    run_on_cores(result_count.div_ceil(indices_per_take), work_on_parts);
    results_of_all.into_inner().unwrap()
}

/// `work_on_parts` on as many threads as there are parts to do, one a core at most.
pub(super) fn run_on_cores(part_count: usize, work_on_parts: impl Fn() + Sync + Copy + Send) {
    if part_count < 2 {
        return work_on_parts();
    }
    std::thread::scope(|scope| {
        for _ in 0..core_count().min(part_count) {
            scope.spawn(work_on_parts);
        }
    });
}

/// Sorts a list in which nothing is there twice, in 2^`part_halvings` parts. (`sort_on_cores` finds the two sorted halves and only
/// merges them)
pub(super) fn sort_on_cores<T: Ord + Send>(sorted_list: &mut [T], part_halvings: u32) {
    if part_halvings == 0 {
        return sorted_list.sort_unstable();
    }
    let (first_half, second_half) = sorted_list.split_at_mut(sorted_list.len() / 2);
    std::thread::scope(|scope| {
        scope.spawn(|| sort_on_cores(first_half, part_halvings - 1));
        sort_on_cores(second_half, part_halvings - 1);
    });
    sorted_list.sort();
}

/// Where the runs of entries with the same key begin in a sorted list, and behind them its length.
pub(super) fn starts_of_runs<T>(list: &[T], key_of: impl Fn(&T) -> u32) -> Vec<usize> {
    let begins_run = |&index: &usize| index == 0 || key_of(&list[index]) != key_of(&list[index - 1]);
    let mut run_starts: Vec<usize> = (0..list.len()).filter(begins_run).collect();
    run_starts.push(list.len());
    run_starts
}
