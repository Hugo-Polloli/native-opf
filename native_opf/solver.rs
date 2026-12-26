// Copyright (c) 2026 Hugo Polloli
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

//! Grid OPF v9.1: Sparse AC-OPF solver with supernodal 4x4 block LDL^T and SIMD kernels.
//!
//! Architecture:
//! 1. IPM Math:
//!    - Unbounded non-slack bus angles per MATPOWER/PowerModels (slack angle fixed at 0)
//!    - Mehrotra Predictor-Corrector + one-sided lower-only Gondzio MCC (with double-negative guard)
//!    - Exact complete-pivoting 4x4 Bunch-Parlett inertia control + exact Newton polish (err <= 1e-2)
//!    - Fused single-backsolve monotone RECOVERY with 3x centering (0.45 * mu) and smart refinement gating
//! 2. Linear Algebra & CPU Systems:
//!    - FIFO-bucketed greedy min-fill ordering + O(n) etree postorder
//!    - O(nnz_L) etree symbolic factorization + zero-bloat subset supernodes
//!    - Tiered AVX-512 (avx512f+avx512dq+fma) / AVX2+FMA / scalar 4x4 and panel SYRK microkernels
//!    - Sparse-only original matrix storage + parallel bus-gather assembly, corrector, MCC, eq, residual
//!    - O(nnz_L) pure-Rust sparse scalar SPD LDL^T transformer start (zero SciPy dependency)
//!    - Panic-safe persistent thread pool with deterministic sn_start spillover merge
#![allow(clippy::needless_range_loop)]

use std::cell::UnsafeCell;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
use std::arch::x86_64::*;

type V = [f64; 4];
type M = [V; 4];
const ZERO: M = [[0.; 4]; 4];

/// NaN-propagating maximum: unlike `f64::max` (IEEE maxNum where `0.0.max(NaN) == 0.0`),
/// any NaN input propagates as NaN so convergence checks can never falsely accept NaN.
#[inline(always)]
fn max_nan(a: f64, b: f64) -> f64 {
    if b.is_nan() || b > a { b } else { a }
}

// ============================================================================
// Global Shared Lock-Free Per-Worker Persistent Thread Pool (Panic-Safe)
// ============================================================================
#[derive(Copy, Clone)]
struct TaskPayload {
    func: fn(*const u8, usize, usize),
    data: *const u8,
}
unsafe impl Send for TaskPayload {}
unsafe impl Sync for TaskPayload {}

#[repr(C, align(128))]
struct WorkerSlot {
    gen: AtomicUsize,
    parked: AtomicBool,
    mu: Mutex<()>,
    cv: Condvar,
}

struct PoolInner {
    run_lock: Mutex<()>,
    task: UnsafeCell<TaskPayload>,
    workers: AtomicUsize,
    done: AtomicUsize,
    panicked: AtomicBool,
    slots: Vec<WorkerSlot>,
    n_threads: usize,
    shutdown: AtomicBool,
}
unsafe impl Send for PoolInner {}
unsafe impl Sync for PoolInner {}

struct ThreadPool {
    pid: u32,
    inner: Arc<PoolInner>,
    handles: Vec<JoinHandle<()>>,
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        if std::process::id() != self.pid {
            // After POSIX fork(), parent worker threads no longer exist in the child.
            return;
        }
        self.inner.shutdown.store(true, Ordering::Release);
        for slot in &self.inner.slots {
            let _guard = slot.mu.lock().unwrap_or_else(|e| e.into_inner());
            slot.cv.notify_one();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

impl ThreadPool {
    fn new(n_threads: usize) -> Self {
        let n_threads = n_threads.max(1);
        let mut slots = Vec::with_capacity(n_threads.saturating_sub(1));
        for _ in 1..n_threads {
            slots.push(WorkerSlot {
                gen: AtomicUsize::new(0),
                parked: AtomicBool::new(false),
                mu: Mutex::new(()),
                cv: Condvar::new(),
            });
        }
        let inner = Arc::new(PoolInner {
            run_lock: Mutex::new(()),
            task: UnsafeCell::new(TaskPayload {
                func: |_, _, _| {},
                data: std::ptr::null(),
            }),
            workers: AtomicUsize::new(1),
            done: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            slots,
            n_threads,
            shutdown: AtomicBool::new(false),
        });
        let mut handles = Vec::with_capacity(n_threads.saturating_sub(1));
        for tid in 1..n_threads {
            let shared = Arc::clone(&inner);
            handles.push(thread::spawn(move || {
                struct DoneGuard<'a>(&'a PoolInner);
                impl<'a> Drop for DoneGuard<'a> {
                    fn drop(&mut self) {
                        self.0.done.fetch_add(1, Ordering::Release);
                    }
                }
                let slot = &shared.slots[tid - 1];
                let mut seen = 0usize;
                loop {
                    let mut next_gen = 0usize;
                    let mut woke = false;
                    for _ in 0..3000 {
                        if shared.shutdown.load(Ordering::Relaxed) {
                            return;
                        }
                        let g = slot.gen.load(Ordering::Acquire);
                        if g != seen {
                            next_gen = g;
                            woke = true;
                            break;
                        }
                        std::hint::spin_loop();
                    }
                    if !woke {
                        let mut guard = slot.mu.lock().unwrap_or_else(|e| e.into_inner());
                        slot.parked.store(true, Ordering::SeqCst);
                        loop {
                            let g = slot.gen.load(Ordering::SeqCst);
                            if g != seen {
                                slot.parked.store(false, Ordering::Relaxed);
                                next_gen = g;
                                break;
                            }
                            if shared.shutdown.load(Ordering::Acquire) {
                                return;
                            }
                            guard = slot.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                        }
                    }
                    seen = next_gen;
                    let _done = DoneGuard(&shared);
                    let payload = unsafe { *shared.task.get() };
                    let nw = shared.workers.load(Ordering::Acquire);
                    if catch_unwind(AssertUnwindSafe(|| {
                        (payload.func)(payload.data, tid, nw);
                    }))
                    .is_err()
                    {
                        shared.panicked.store(true, Ordering::Release);
                    }
                }
            }));
        }
        Self { pid: std::process::id(), inner, handles }
    }

    // A later plan may request more chunks than this persistent pool has
    // workers. Every chunk must still be processed exactly once.
    fn run_chunks<F: Fn(usize) + Sync>(&self, chunks: usize, f: F) {
        self.run(chunks, |tid, workers| {
            for i in (tid..chunks).step_by(workers) {
                f(i);
            }
        });
    }

    fn run<F: Fn(usize, usize) + Sync>(&self, max_workers: usize, f: F) {
        let workers = max_workers.min(self.inner.n_threads).max(1);
        if workers <= 1 || std::process::id() != self.pid {
            f(0, 1);
            return;
        }
        fn trampoline<F: Fn(usize, usize) + Sync>(data: *const u8, tid: usize, nw: usize) {
            let f = unsafe { &*(data as *const F) };
            f(tid, nw);
        }
        struct WaitGuard<'a> {
            inner: &'a PoolInner,
            target: usize,
        }
        impl<'a> Drop for WaitGuard<'a> {
            fn drop(&mut self) {
                let mut spins = 0u32;
                while self.inner.done.load(Ordering::Acquire) < self.target {
                    if spins < 4000 {
                        std::hint::spin_loop();
                        spins += 1;
                    } else {
                        thread::yield_now();
                    }
                }
            }
        }
        let _run_guard = self.inner.run_lock.lock().unwrap_or_else(|e| e.into_inner());
        // Write only the non-atomic payload; synchronization atomics live outside UnsafeCell.
        unsafe {
            *self.inner.task.get() = TaskPayload {
                func: trampoline::<F>,
                data: (&f as *const F) as *const u8,
            };
        }
        self.inner.panicked.store(false, Ordering::Relaxed);
        self.inner.workers.store(workers, Ordering::Release);
        self.inner.done.store(0, Ordering::Release);
        std::sync::atomic::fence(Ordering::SeqCst);
        let wait_guard = WaitGuard {
            inner: &self.inner,
            target: workers - 1,
        };
        for tid in 1..workers {
            let slot = &self.inner.slots[tid - 1];
            let g = slot.gen.load(Ordering::Relaxed) + 1;
            slot.gen.store(g, Ordering::SeqCst);
            if slot.parked.load(Ordering::SeqCst) {
                let _guard = slot.mu.lock().unwrap_or_else(|e| e.into_inner());
                slot.cv.notify_one();
            }
        }
        f(0, workers);
        drop(wait_guard);
        if self.inner.panicked.load(Ordering::Acquire) {
            panic!("worker thread panicked during parallel region");
        }
    }
}

/// Detect SMT threads per physical core so non-SMT CPUs (ARM64, Apple Silicon,
/// non-SMT x86 VMs, Arrow Lake) do not lose half their physical cores by default.
fn detect_threads_per_core() -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{__cpuid, __cpuid_count};
        // Safe in Rust 1.94+, unsafe in older Rust 1.79-1.93.
        #[allow(unused_unsafe)]
        unsafe {
            let leaf0 = __cpuid(0);
            // GenuineIntel: EBX="Genu", EDX="ineI", ECX="ntel"
            let is_intel = leaf0.ebx == 0x756e_6547 && leaf0.edx == 0x4965_6e69 && leaf0.ecx == 0x6c65_746e;
            // AuthenticAMD: EBX="Auth", EDX="enti", ECX="cAMD"
            let is_amd = leaf0.ebx == 0x6874_7541 && leaf0.edx == 0x6974_6e65 && leaf0.ecx == 0x444d_4163;
            if is_amd {
                let ext0 = __cpuid(0x8000_0000);
                if ext0.eax >= 0x8000_001E {
                    let topo = __cpuid(0x8000_001E);
                    let tpc = (((topo.ebx >> 8) & 0xFF) + 1) as usize;
                    if (1..=4).contains(&tpc) {
                        return tpc;
                    }
                }
            } else if is_intel && leaf0.eax >= 0x0B {
                let smt = __cpuid_count(0x0B, 0);
                let level_type = (smt.ecx >> 8) & 0xFF;
                let tpc = (smt.ebx & 0xFFFF) as usize;
                if level_type == 1 && (1..=4).contains(&tpc) {
                    return tpc;
                }
            }
        }
        1
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        1
    }
}

fn configured_threads() -> usize {
    let avail = thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let tpc = detect_threads_per_core();
    let phys = (avail / tpc).clamp(1, 8);
    if let Ok(s) = std::env::var("OPF_THREADS") {
        if let Ok(v) = s.parse::<usize>() {
            return v.clamp(1, avail.min(16));
        }
    }
    phys
}

static GLOBAL_POOL: OnceLock<Option<ThreadPool>> = OnceLock::new();

#[inline]
fn get_pool(n_threads: usize) -> Option<&'static ThreadPool> {
    if n_threads <= 1 {
        return None;
    }
    let pool = GLOBAL_POOL
        .get_or_init(|| {
            let avail = thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
            let max_t = avail.min(16);
            if max_t > 1 {
                Some(ThreadPool::new(max_t))
            } else {
                None
            }
        })
        .as_ref()?;
    // After POSIX fork(), worker threads spawned in the parent do not exist in the child.
    // Fall back cleanly to sequential execution instead of spinning forever on missing workers.
    if std::process::id() != pool.pid {
        return None;
    }
    Some(pool)
}

// ============================================================================
// Vectorized Math & Hoisted Zero-Shuffle AVX-512 / AVX2 Kernels
// ============================================================================
#[inline(always)]
fn dot4(u: V, v: V) -> f64 {
    u[0] * v[0] + u[1] * v[1] + u[2] * v[2] + u[3] * v[3]
}

/// b -= A * x (4 independent FMA chains)
#[inline(always)]
fn sub_mv(b: &mut V, a: &M, x: V) {
    let x0 = x[0]; let x1 = x[1]; let x2 = x[2]; let x3 = x[3];
    b[0] -= a[0][0].mul_add(x0, a[0][1].mul_add(x1, a[0][2].mul_add(x2, a[0][3] * x3)));
    b[1] -= a[1][0].mul_add(x0, a[1][1].mul_add(x1, a[1][2].mul_add(x2, a[1][3] * x3)));
    b[2] -= a[2][0].mul_add(x0, a[2][1].mul_add(x1, a[2][2].mul_add(x2, a[2][3] * x3)));
    b[3] -= a[3][0].mul_add(x0, a[3][1].mul_add(x1, a[3][2].mul_add(x2, a[3][3] * x3)));
}

#[inline(always)]
fn mul_mv(a: &M, x: V) -> V {
    let x0 = x[0]; let x1 = x[1]; let x2 = x[2]; let x3 = x[3];
    [
        a[0][0].mul_add(x0, a[0][1].mul_add(x1, a[0][2].mul_add(x2, a[0][3] * x3))),
        a[1][0].mul_add(x0, a[1][1].mul_add(x1, a[1][2].mul_add(x2, a[1][3] * x3))),
        a[2][0].mul_add(x0, a[2][1].mul_add(x1, a[2][2].mul_add(x2, a[2][3] * x3))),
        a[3][0].mul_add(x0, a[3][1].mul_add(x1, a[3][2].mul_add(x2, a[3][3] * x3))),
    ]
}

/// b -= A^T * x (ZERO horizontal adds! 4 contiguous 256-bit FMAs!)
#[inline(always)]
fn sub_mtv(b: &mut V, a: &M, x: V) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    unsafe {
        let mut vb = _mm256_loadu_pd(b.as_ptr());
        let ap = a.as_ptr() as *const f64;
        vb = _mm256_fnmadd_pd(_mm256_set1_pd(x[0]), _mm256_loadu_pd(ap), vb);
        vb = _mm256_fnmadd_pd(_mm256_set1_pd(x[1]), _mm256_loadu_pd(ap.add(4)), vb);
        vb = _mm256_fnmadd_pd(_mm256_set1_pd(x[2]), _mm256_loadu_pd(ap.add(8)), vb);
        vb = _mm256_fnmadd_pd(_mm256_set1_pd(x[3]), _mm256_loadu_pd(ap.add(12)), vb);
        _mm256_storeu_pd(b.as_mut_ptr(), vb);
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    {
        for j in 0..4 {
            b[j] -= a[0][j] * x[0] + a[1][j] * x[1] + a[2][j] * x[2] + a[3][j] * x[3];
        }
    }
}

/// dst += src for a 4x4 block (2x AVX-512 / 4x AVX2 / scalar).
#[inline(always)]
fn add_block_4x4(dst: &mut M, src: &M) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
    unsafe {
        let dp = dst.as_mut_ptr() as *mut f64;
        let sp = src.as_ptr() as *const f64;
        _mm512_storeu_pd(dp, _mm512_add_pd(_mm512_loadu_pd(dp), _mm512_loadu_pd(sp)));
        _mm512_storeu_pd(dp.add(8), _mm512_add_pd(_mm512_loadu_pd(dp.add(8)), _mm512_loadu_pd(sp.add(8))));
        return;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma",
        not(all(target_feature = "avx512f", target_feature = "avx512dq"))
    ))]
    unsafe {
        let dp = dst.as_mut_ptr() as *mut f64;
        let sp = src.as_ptr() as *const f64;
        _mm256_storeu_pd(dp, _mm256_add_pd(_mm256_loadu_pd(dp), _mm256_loadu_pd(sp)));
        _mm256_storeu_pd(dp.add(4), _mm256_add_pd(_mm256_loadu_pd(dp.add(4)), _mm256_loadu_pd(sp.add(4))));
        _mm256_storeu_pd(dp.add(8), _mm256_add_pd(_mm256_loadu_pd(dp.add(8)), _mm256_loadu_pd(sp.add(8))));
        _mm256_storeu_pd(dp.add(12), _mm256_add_pd(_mm256_loadu_pd(dp.add(12)), _mm256_loadu_pd(sp.add(12))));
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    {
        for r in 0..4 {
            for c in 0..4 {
                dst[r][c] += src[r][c];
            }
        }
    }
}

/// Hoisted 4x4 right-multiplier `L = A * inv` (4 YMM registers hoisted once per column!)
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
struct HoistedInv {
    b0: __m256d,
    b1: __m256d,
    b2: __m256d,
    b3: __m256d,
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
impl HoistedInv {
    #[inline(always)]
    unsafe fn from_inv(inv: &M) -> Self {
        let p = inv.as_ptr() as *const f64;
        Self {
            b0: _mm256_loadu_pd(p),
            b1: _mm256_loadu_pd(p.add(4)),
            b2: _mm256_loadu_pd(p.add(8)),
            b3: _mm256_loadu_pd(p.add(12)),
        }
    }

    #[inline(always)]
    unsafe fn mul_left(&self, a: &M) -> M {
        let mut out = ZERO;
        let op = out.as_mut_ptr() as *mut f64;
        for i in 0..4 {
            let mut acc = _mm256_mul_pd(_mm256_set1_pd(a[i][0]), self.b0);
            acc = _mm256_fmadd_pd(_mm256_set1_pd(a[i][1]), self.b1, acc);
            acc = _mm256_fmadd_pd(_mm256_set1_pd(a[i][2]), self.b2, acc);
            acc = _mm256_fmadd_pd(_mm256_set1_pd(a[i][3]), self.b3, acc);
            _mm256_storeu_pd(op.add(4 * i), acc);
        }
        out
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
struct HoistedAt {
    at0: __m512d,
    at1: __m512d,
    at2: __m512d,
    at3: __m512d,
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
impl HoistedAt {
    #[inline(always)]
    unsafe fn from_at(at: &AtDup) -> Self {
        Self {
            at0: _mm512_load_pd(at.rows[0].as_ptr()),
            at1: _mm512_load_pd(at.rows[1].as_ptr()),
            at2: _mm512_load_pd(at.rows[2].as_ptr()),
            at3: _mm512_load_pd(at.rows[3].as_ptr()),
        }
    }

    #[inline(always)]
    unsafe fn sub_packed(&self, dst: &mut M, lp: &HoistedL) {
        let ptr_d = dst.as_mut_ptr() as *mut f64;
        let mut d01 = _mm512_loadu_pd(ptr_d);
        let mut d23 = _mm512_loadu_pd(ptr_d.add(8));
        d01 = _mm512_fnmadd_pd(lp.l01[0], self.at0, d01);
        d01 = _mm512_fnmadd_pd(lp.l01[1], self.at1, d01);
        d01 = _mm512_fnmadd_pd(lp.l01[2], self.at2, d01);
        d01 = _mm512_fnmadd_pd(lp.l01[3], self.at3, d01);
        d23 = _mm512_fnmadd_pd(lp.l23[0], self.at0, d23);
        d23 = _mm512_fnmadd_pd(lp.l23[1], self.at1, d23);
        d23 = _mm512_fnmadd_pd(lp.l23[2], self.at2, d23);
        d23 = _mm512_fnmadd_pd(lp.l23[3], self.at3, d23);
        _mm512_storeu_pd(ptr_d, d01);
        _mm512_storeu_pd(ptr_d.add(8), d23);
    }

    #[allow(dead_code)]
    #[inline(always)]
    unsafe fn sub_with_l(&self, dst: &mut M, l: &M) {
        let lp = HoistedL::from_l(l);
        self.sub_packed(dst, &lp);
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma",
    not(all(target_feature = "avx512f", target_feature = "avx512dq"))
))]
struct HoistedAt256 {
    at0: __m256d,
    at1: __m256d,
    at2: __m256d,
    at3: __m256d,
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma",
    not(all(target_feature = "avx512f", target_feature = "avx512dq"))
))]
impl HoistedAt256 {
    #[inline(always)]
    unsafe fn from_at(at: &AtDup) -> Self {
        Self {
            at0: _mm256_load_pd(at.rows[0].as_ptr()),
            at1: _mm256_load_pd(at.rows[1].as_ptr()),
            at2: _mm256_load_pd(at.rows[2].as_ptr()),
            at3: _mm256_load_pd(at.rows[3].as_ptr()),
        }
    }

    #[inline(always)]
    unsafe fn sub_with_l(&self, dst: &mut M, l: &M) {
        let ptr_d = dst.as_mut_ptr() as *mut f64;
        for r in 0..4 {
            let mut d = _mm256_loadu_pd(ptr_d.add(4 * r));
            d = _mm256_fnmadd_pd(_mm256_set1_pd(l[r][0]), self.at0, d);
            d = _mm256_fnmadd_pd(_mm256_set1_pd(l[r][1]), self.at1, d);
            d = _mm256_fnmadd_pd(_mm256_set1_pd(l[r][2]), self.at2, d);
            d = _mm256_fnmadd_pd(_mm256_set1_pd(l[r][3]), self.at3, d);
            _mm256_storeu_pd(ptr_d.add(4 * r), d);
        }
    }
}

#[allow(dead_code)]
#[inline(always)]
fn product(a: M, b: M) -> M {
    let mut c = ZERO;
    for i in 0..4 {
        let a0 = a[i][0]; let a1 = a[i][1]; let a2 = a[i][2]; let a3 = a[i][3];
        for j in 0..4 {
            c[i][j] = a0 * b[0][j] + a1 * b[1][j] + a2 * b[2][j] + a3 * b[3][j];
        }
    }
    c
}

#[repr(C, align(64))]
#[derive(Copy, Clone)]
struct AtDup {
    rows: [[f64; 8]; 4],
}
impl Default for AtDup {
    fn default() -> Self {
        Self { rows: [[0.0; 8]; 4] }
    }
}
impl AtDup {
    #[inline(always)]
    fn from_a(a: &M) -> Self {
        Self {
            rows: [
                [a[0][0], a[1][0], a[2][0], a[3][0], a[0][0], a[1][0], a[2][0], a[3][0]],
                [a[0][1], a[1][1], a[2][1], a[3][1], a[0][1], a[1][1], a[2][1], a[3][1]],
                [a[0][2], a[1][2], a[2][2], a[3][2], a[0][2], a[1][2], a[2][2], a[3][2]],
                [a[0][3], a[1][3], a[2][3], a[3][3], a[0][3], a[1][3], a[2][3], a[3][3]],
            ],
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
#[derive(Copy, Clone)]
struct HoistedL {
    l01: [__m512d; 4],
    l23: [__m512d; 4],
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
impl Default for HoistedL {
    fn default() -> Self {
        unsafe {
            let z = _mm512_setzero_pd();
            Self { l01: [z; 4], l23: [z; 4] }
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
impl HoistedL {
    #[inline(always)]
    unsafe fn from_l(l: &M) -> Self {
        Self {
            l01: [
                _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_set1_pd(l[0][0])), _mm256_set1_pd(l[1][0]), 1),
                _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_set1_pd(l[0][1])), _mm256_set1_pd(l[1][1]), 1),
                _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_set1_pd(l[0][2])), _mm256_set1_pd(l[1][2]), 1),
                _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_set1_pd(l[0][3])), _mm256_set1_pd(l[1][3]), 1),
            ],
            l23: [
                _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_set1_pd(l[2][0])), _mm256_set1_pd(l[3][0]), 1),
                _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_set1_pd(l[2][1])), _mm256_set1_pd(l[3][1]), 1),
                _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_set1_pd(l[2][2])), _mm256_set1_pd(l[3][2]), 1),
                _mm512_insertf64x4(_mm512_castpd256_pd512(_mm256_set1_pd(l[2][3])), _mm256_set1_pd(l[3][3]), 1),
            ],
        }
    }

    #[inline(always)]
    unsafe fn sub_into(&self, dst: &mut M, at: &AtDup) {
        let ptr_d = dst.as_mut_ptr() as *mut f64;
        let at0 = _mm512_load_pd(at.rows[0].as_ptr());
        let at1 = _mm512_load_pd(at.rows[1].as_ptr());
        let at2 = _mm512_load_pd(at.rows[2].as_ptr());
        let at3 = _mm512_load_pd(at.rows[3].as_ptr());

        let mut d01 = _mm512_loadu_pd(ptr_d);
        let mut d23 = _mm512_loadu_pd(ptr_d.add(8));

        d01 = _mm512_fnmadd_pd(self.l01[0], at0, d01);
        d01 = _mm512_fnmadd_pd(self.l01[1], at1, d01);
        d01 = _mm512_fnmadd_pd(self.l01[2], at2, d01);
        d01 = _mm512_fnmadd_pd(self.l01[3], at3, d01);

        d23 = _mm512_fnmadd_pd(self.l23[0], at0, d23);
        d23 = _mm512_fnmadd_pd(self.l23[1], at1, d23);
        d23 = _mm512_fnmadd_pd(self.l23[2], at2, d23);
        d23 = _mm512_fnmadd_pd(self.l23[3], at3, d23);

        _mm512_storeu_pd(ptr_d, d01);
        _mm512_storeu_pd(ptr_d.add(8), d23);
    }
}

#[allow(dead_code)]
#[inline(always)]
fn sub_mm_4x4_atdup(dst: &mut M, l: &M, at: &AtDup) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
    unsafe {
        HoistedL::from_l(l).sub_into(dst, at);
        return;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma",
        not(all(target_feature = "avx512f", target_feature = "avx512dq"))
    ))]
    unsafe {
        HoistedAt256::from_at(at).sub_with_l(dst, l);
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    {
        for r in 0..4 {
            let l0 = l[r][0]; let l1 = l[r][1]; let l2 = l[r][2]; let l3 = l[r][3];
            for s in 0..4 {
                dst[r][s] -= l0 * at.rows[0][s] + l1 * at.rows[1][s] + l2 * at.rows[2][s] + l3 * at.rows[3][s];
            }
        }
    }
}

/// Row-major lower-triangle panel SYRK (8x16 AVX-512 / 4x8 AVX2+FMA / scalar).
fn syrk_lower_rm(
    m_rows: usize,
    kw: usize,
    ld: usize,
    l_cm: &[f64],
    a_cm: &[f64],
    u_rm: &mut [f64],
    u_ld: usize,
    i_start: usize,
    i_end: usize,
) {
    assert!(
        i_start <= i_end
            && i_end <= m_rows
            && (i_start % 4 == 0)
            && (i_end % 4 == 0)
            && m_rows <= ld
            && m_rows <= u_ld
            && l_cm.len() >= kw * ld
            && a_cm.len() >= kw * ld
            && u_rm.len() >= (i_end - i_start) * u_ld
    );
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
    unsafe {
        let mut i = i_start;
        while i + 8 <= i_end {
            let j_limit = (i + 8).min(m_rows);
            let mut j = 0usize;
            while j + 16 <= j_limit {
                let mut c00 = _mm512_setzero_pd(); let mut c01 = _mm512_setzero_pd();
                let mut c10 = _mm512_setzero_pd(); let mut c11 = _mm512_setzero_pd();
                let mut c20 = _mm512_setzero_pd(); let mut c21 = _mm512_setzero_pd();
                let mut c30 = _mm512_setzero_pd(); let mut c31 = _mm512_setzero_pd();
                let mut c40 = _mm512_setzero_pd(); let mut c41 = _mm512_setzero_pd();
                let mut c50 = _mm512_setzero_pd(); let mut c51 = _mm512_setzero_pd();
                let mut c60 = _mm512_setzero_pd(); let mut c61 = _mm512_setzero_pd();
                let mut c70 = _mm512_setzero_pd(); let mut c71 = _mm512_setzero_pd();

                let mut l_ptr = l_cm.as_ptr().add(i);
                let mut a_ptr = a_cm.as_ptr().add(j);
                for _k in 0..kw {
                    let av0 = _mm512_loadu_pd(a_ptr);
                    let av1 = _mm512_loadu_pd(a_ptr.add(8));
                    let l0 = _mm512_set1_pd(*l_ptr);        c00 = _mm512_fmadd_pd(l0, av0, c00); c01 = _mm512_fmadd_pd(l0, av1, c01);
                    let l1 = _mm512_set1_pd(*l_ptr.add(1)); c10 = _mm512_fmadd_pd(l1, av0, c10); c11 = _mm512_fmadd_pd(l1, av1, c11);
                    let l2 = _mm512_set1_pd(*l_ptr.add(2)); c20 = _mm512_fmadd_pd(l2, av0, c20); c21 = _mm512_fmadd_pd(l2, av1, c21);
                    let l3 = _mm512_set1_pd(*l_ptr.add(3)); c30 = _mm512_fmadd_pd(l3, av0, c30); c31 = _mm512_fmadd_pd(l3, av1, c31);
                    let l4 = _mm512_set1_pd(*l_ptr.add(4)); c40 = _mm512_fmadd_pd(l4, av0, c40); c41 = _mm512_fmadd_pd(l4, av1, c41);
                    let l5 = _mm512_set1_pd(*l_ptr.add(5)); c50 = _mm512_fmadd_pd(l5, av0, c50); c51 = _mm512_fmadd_pd(l5, av1, c51);
                    let l6 = _mm512_set1_pd(*l_ptr.add(6)); c60 = _mm512_fmadd_pd(l6, av0, c60); c61 = _mm512_fmadd_pd(l6, av1, c61);
                    let l7 = _mm512_set1_pd(*l_ptr.add(7)); c70 = _mm512_fmadd_pd(l7, av0, c70); c71 = _mm512_fmadd_pd(l7, av1, c71);
                    l_ptr = l_ptr.add(ld);
                    a_ptr = a_ptr.add(ld);
                }
                let ub = u_rm.as_mut_ptr().add((i - i_start) * u_ld + j);
                _mm512_storeu_pd(ub, c00);              _mm512_storeu_pd(ub.add(8), c01);
                _mm512_storeu_pd(ub.add(u_ld), c10);    _mm512_storeu_pd(ub.add(u_ld + 8), c11);
                _mm512_storeu_pd(ub.add(2 * u_ld), c20); _mm512_storeu_pd(ub.add(2 * u_ld + 8), c21);
                _mm512_storeu_pd(ub.add(3 * u_ld), c30); _mm512_storeu_pd(ub.add(3 * u_ld + 8), c31);
                _mm512_storeu_pd(ub.add(4 * u_ld), c40); _mm512_storeu_pd(ub.add(4 * u_ld + 8), c41);
                _mm512_storeu_pd(ub.add(5 * u_ld), c50); _mm512_storeu_pd(ub.add(5 * u_ld + 8), c51);
                _mm512_storeu_pd(ub.add(6 * u_ld), c60); _mm512_storeu_pd(ub.add(6 * u_ld + 8), c61);
                _mm512_storeu_pd(ub.add(7 * u_ld), c70); _mm512_storeu_pd(ub.add(7 * u_ld + 8), c71);
                j += 16;
            }
            while j + 8 <= j_limit {
                let mut c0 = _mm512_setzero_pd(); let mut c1 = _mm512_setzero_pd();
                let mut c2 = _mm512_setzero_pd(); let mut c3 = _mm512_setzero_pd();
                let mut c4 = _mm512_setzero_pd(); let mut c5 = _mm512_setzero_pd();
                let mut c6 = _mm512_setzero_pd(); let mut c7 = _mm512_setzero_pd();
                let mut l_ptr = l_cm.as_ptr().add(i);
                let mut a_ptr = a_cm.as_ptr().add(j);
                for _k in 0..kw {
                    let av = _mm512_loadu_pd(a_ptr);
                    c0 = _mm512_fmadd_pd(_mm512_set1_pd(*l_ptr), av, c0);
                    c1 = _mm512_fmadd_pd(_mm512_set1_pd(*l_ptr.add(1)), av, c1);
                    c2 = _mm512_fmadd_pd(_mm512_set1_pd(*l_ptr.add(2)), av, c2);
                    c3 = _mm512_fmadd_pd(_mm512_set1_pd(*l_ptr.add(3)), av, c3);
                    c4 = _mm512_fmadd_pd(_mm512_set1_pd(*l_ptr.add(4)), av, c4);
                    c5 = _mm512_fmadd_pd(_mm512_set1_pd(*l_ptr.add(5)), av, c5);
                    c6 = _mm512_fmadd_pd(_mm512_set1_pd(*l_ptr.add(6)), av, c6);
                    c7 = _mm512_fmadd_pd(_mm512_set1_pd(*l_ptr.add(7)), av, c7);
                    l_ptr = l_ptr.add(ld);
                    a_ptr = a_ptr.add(ld);
                }
                let ub = u_rm.as_mut_ptr().add((i - i_start) * u_ld + j);
                _mm512_storeu_pd(ub, c0); _mm512_storeu_pd(ub.add(u_ld), c1);
                _mm512_storeu_pd(ub.add(2 * u_ld), c2); _mm512_storeu_pd(ub.add(3 * u_ld), c3);
                _mm512_storeu_pd(ub.add(4 * u_ld), c4); _mm512_storeu_pd(ub.add(5 * u_ld), c5);
                _mm512_storeu_pd(ub.add(6 * u_ld), c6); _mm512_storeu_pd(ub.add(7 * u_ld), c7);
                j += 8;
            }
            if j + 4 <= j_limit {
                let mut c0 = _mm256_setzero_pd(); let mut c1 = _mm256_setzero_pd();
                let mut c2 = _mm256_setzero_pd(); let mut c3 = _mm256_setzero_pd();
                let mut c4 = _mm256_setzero_pd(); let mut c5 = _mm256_setzero_pd();
                let mut c6 = _mm256_setzero_pd(); let mut c7 = _mm256_setzero_pd();
                let mut l_ptr = l_cm.as_ptr().add(i);
                let mut a_ptr = a_cm.as_ptr().add(j);
                for _k in 0..kw {
                    let av = _mm256_loadu_pd(a_ptr);
                    c0 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr), av, c0);
                    c1 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr.add(1)), av, c1);
                    c2 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr.add(2)), av, c2);
                    c3 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr.add(3)), av, c3);
                    c4 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr.add(4)), av, c4);
                    c5 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr.add(5)), av, c5);
                    c6 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr.add(6)), av, c6);
                    c7 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr.add(7)), av, c7);
                    l_ptr = l_ptr.add(ld);
                    a_ptr = a_ptr.add(ld);
                }
                let ub = u_rm.as_mut_ptr().add((i - i_start) * u_ld + j);
                _mm256_storeu_pd(ub, c0); _mm256_storeu_pd(ub.add(u_ld), c1);
                _mm256_storeu_pd(ub.add(2 * u_ld), c2); _mm256_storeu_pd(ub.add(3 * u_ld), c3);
                _mm256_storeu_pd(ub.add(4 * u_ld), c4); _mm256_storeu_pd(ub.add(5 * u_ld), c5);
                _mm256_storeu_pd(ub.add(6 * u_ld), c6); _mm256_storeu_pd(ub.add(7 * u_ld), c7);
            }
            i += 8;
        }
        if i + 4 <= i_end {
            let j_limit = (i + 4).min(m_rows);
            let mut j = 0usize;
            while j + 8 <= j_limit {
                let mut c0 = _mm512_setzero_pd(); let mut c1 = _mm512_setzero_pd();
                let mut c2 = _mm512_setzero_pd(); let mut c3 = _mm512_setzero_pd();
                let mut l_ptr = l_cm.as_ptr().add(i);
                let mut a_ptr = a_cm.as_ptr().add(j);
                for _k in 0..kw {
                    let av = _mm512_loadu_pd(a_ptr);
                    c0 = _mm512_fmadd_pd(_mm512_set1_pd(*l_ptr), av, c0);
                    c1 = _mm512_fmadd_pd(_mm512_set1_pd(*l_ptr.add(1)), av, c1);
                    c2 = _mm512_fmadd_pd(_mm512_set1_pd(*l_ptr.add(2)), av, c2);
                    c3 = _mm512_fmadd_pd(_mm512_set1_pd(*l_ptr.add(3)), av, c3);
                    l_ptr = l_ptr.add(ld);
                    a_ptr = a_ptr.add(ld);
                }
                let ub = u_rm.as_mut_ptr().add((i - i_start) * u_ld + j);
                _mm512_storeu_pd(ub, c0); _mm512_storeu_pd(ub.add(u_ld), c1);
                _mm512_storeu_pd(ub.add(2 * u_ld), c2); _mm512_storeu_pd(ub.add(3 * u_ld), c3);
                j += 8;
            }
            if j + 4 <= j_limit {
                let mut c0 = _mm256_setzero_pd(); let mut c1 = _mm256_setzero_pd();
                let mut c2 = _mm256_setzero_pd(); let mut c3 = _mm256_setzero_pd();
                let mut l_ptr = l_cm.as_ptr().add(i);
                let mut a_ptr = a_cm.as_ptr().add(j);
                for _k in 0..kw {
                    let av = _mm256_loadu_pd(a_ptr);
                    c0 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr), av, c0);
                    c1 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr.add(1)), av, c1);
                    c2 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr.add(2)), av, c2);
                    c3 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr.add(3)), av, c3);
                    l_ptr = l_ptr.add(ld);
                    a_ptr = a_ptr.add(ld);
                }
                let ub = u_rm.as_mut_ptr().add((i - i_start) * u_ld + j);
                _mm256_storeu_pd(ub, c0); _mm256_storeu_pd(ub.add(u_ld), c1);
                _mm256_storeu_pd(ub.add(2 * u_ld), c2); _mm256_storeu_pd(ub.add(3 * u_ld), c3);
            }
        }
        return;
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma",
        not(all(target_feature = "avx512f", target_feature = "avx512dq"))
    ))]
    unsafe {
        let mut i = i_start;
        while i + 4 <= i_end {
            let j_limit = (i + 4).min(m_rows);
            let mut j = 0usize;
            while j + 8 <= j_limit {
                let mut c00 = _mm256_setzero_pd(); let mut c01 = _mm256_setzero_pd();
                let mut c10 = _mm256_setzero_pd(); let mut c11 = _mm256_setzero_pd();
                let mut c20 = _mm256_setzero_pd(); let mut c21 = _mm256_setzero_pd();
                let mut c30 = _mm256_setzero_pd(); let mut c31 = _mm256_setzero_pd();
                let mut l_ptr = l_cm.as_ptr().add(i);
                let mut a_ptr = a_cm.as_ptr().add(j);
                for _k in 0..kw {
                    let av0 = _mm256_loadu_pd(a_ptr);
                    let av1 = _mm256_loadu_pd(a_ptr.add(4));
                    let l0 = _mm256_set1_pd(*l_ptr);        c00 = _mm256_fmadd_pd(l0, av0, c00); c01 = _mm256_fmadd_pd(l0, av1, c01);
                    let l1 = _mm256_set1_pd(*l_ptr.add(1)); c10 = _mm256_fmadd_pd(l1, av0, c10); c11 = _mm256_fmadd_pd(l1, av1, c11);
                    let l2 = _mm256_set1_pd(*l_ptr.add(2)); c20 = _mm256_fmadd_pd(l2, av0, c20); c21 = _mm256_fmadd_pd(l2, av1, c21);
                    let l3 = _mm256_set1_pd(*l_ptr.add(3)); c30 = _mm256_fmadd_pd(l3, av0, c30); c31 = _mm256_fmadd_pd(l3, av1, c31);
                    l_ptr = l_ptr.add(ld);
                    a_ptr = a_ptr.add(ld);
                }
                let ub = u_rm.as_mut_ptr().add((i - i_start) * u_ld + j);
                _mm256_storeu_pd(ub, c00);              _mm256_storeu_pd(ub.add(4), c01);
                _mm256_storeu_pd(ub.add(u_ld), c10);    _mm256_storeu_pd(ub.add(u_ld + 4), c11);
                _mm256_storeu_pd(ub.add(2 * u_ld), c20); _mm256_storeu_pd(ub.add(2 * u_ld + 4), c21);
                _mm256_storeu_pd(ub.add(3 * u_ld), c30); _mm256_storeu_pd(ub.add(3 * u_ld + 4), c31);
                j += 8;
            }
            if j + 4 <= j_limit {
                let mut c0 = _mm256_setzero_pd(); let mut c1 = _mm256_setzero_pd();
                let mut c2 = _mm256_setzero_pd(); let mut c3 = _mm256_setzero_pd();
                let mut l_ptr = l_cm.as_ptr().add(i);
                let mut a_ptr = a_cm.as_ptr().add(j);
                for _k in 0..kw {
                    let av = _mm256_loadu_pd(a_ptr);
                    c0 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr), av, c0);
                    c1 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr.add(1)), av, c1);
                    c2 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr.add(2)), av, c2);
                    c3 = _mm256_fmadd_pd(_mm256_set1_pd(*l_ptr.add(3)), av, c3);
                    l_ptr = l_ptr.add(ld);
                    a_ptr = a_ptr.add(ld);
                }
                let ub = u_rm.as_mut_ptr().add((i - i_start) * u_ld + j);
                _mm256_storeu_pd(ub, c0); _mm256_storeu_pd(ub.add(u_ld), c1);
                _mm256_storeu_pd(ub.add(2 * u_ld), c2); _mm256_storeu_pd(ub.add(3 * u_ld), c3);
            }
            i += 4;
        }
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    {
        for i in i_start..i_end {
            let j_lim = ((i / 4 + 1) * 4).min(m_rows);
            for j in 0..j_lim {
                let mut s = 0.0;
                for k in 0..kw { s += l_cm[k * ld + i] * a_cm[k * ld + j]; }
                u_rm[(i - i_start) * u_ld + j] = s;
            }
        }
    }
}

// Range-reduction (PIO2_1..PIO2_3) and minimax polynomial constants derived from
// Sun Microsystems fdlibm (e_rem_pio2.c, k_sin.c, k_cos.c):
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
// Developed at SunSoft, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this software is freely
// granted, provided that this notice is preserved.
#[inline(always)]
fn sincos_batch8(x: [f64; 8]) -> ([f64; 8], [f64; 8]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
    unsafe {
        let mut max_abs = 0.0f64;
        for &v in &x { max_abs = max_nan(max_abs, v.abs()); }
        if max_abs > 1e5 || !max_abs.is_finite() {
            let mut sv = [0.0; 8]; let mut cv = [0.0; 8];
            for i in 0..8 { let (s, c) = x[i].sin_cos(); sv[i] = s; cv[i] = c; }
            return (sv, cv);
        }
        let vx = _mm512_loadu_pd(x.as_ptr());
        let inv_pio2 = _mm512_set1_pd(std::f64::consts::FRAC_2_PI);
        let q = _mm512_roundscale_pd::<0x08>(_mm512_mul_pd(vx, inv_pio2));
        let qi = _mm512_cvtpd_epi64(q);

        const PIO2_1: f64 = 1.57079632673412561417e+00;
        const PIO2_2: f64 = 6.07710050650619224932e-11;
        const PIO2_3: f64 = 2.02226624879595063154e-21;
        let mut r = _mm512_fnmadd_pd(q, _mm512_set1_pd(PIO2_1), vx);
        r = _mm512_fnmadd_pd(q, _mm512_set1_pd(PIO2_2), r);
        r = _mm512_fnmadd_pd(q, _mm512_set1_pd(PIO2_3), r);
        let r2 = _mm512_mul_pd(r, r);

        let mut sp = _mm512_fmadd_pd(_mm512_set1_pd(1.58969099521155010221e-10), r2, _mm512_set1_pd(-2.50507602534068634195e-08));
        sp = _mm512_fmadd_pd(sp, r2, _mm512_set1_pd(2.75573137070700676789e-06));
        sp = _mm512_fmadd_pd(sp, r2, _mm512_set1_pd(-1.98412698298579493134e-04));
        sp = _mm512_fmadd_pd(sp, r2, _mm512_set1_pd(8.33333333332248946124e-03));
        sp = _mm512_fmadd_pd(sp, r2, _mm512_set1_pd(-1.66666666666666324348e-01));
        let sin_r = _mm512_fmadd_pd(_mm512_mul_pd(r, r2), sp, r);

        let mut cp = _mm512_fmadd_pd(_mm512_set1_pd(-1.13585365213876817300e-11), r2, _mm512_set1_pd(2.08757232129817482790e-09));
        cp = _mm512_fmadd_pd(cp, r2, _mm512_set1_pd(-2.75573143513906633035e-07));
        cp = _mm512_fmadd_pd(cp, r2, _mm512_set1_pd(2.48015872894767294178e-05));
        cp = _mm512_fmadd_pd(cp, r2, _mm512_set1_pd(-1.38888888888741095749e-03));
        cp = _mm512_fmadd_pd(cp, r2, _mm512_set1_pd(4.16666666666666019037e-02));
        let cos_r = _mm512_fmadd_pd(_mm512_mul_pd(r2, r2), cp, _mm512_fnmadd_pd(_mm512_set1_pd(0.5), r2, _mm512_set1_pd(1.0)));

        let one_i = _mm512_set1_epi64(1);
        let two_i = _mm512_set1_epi64(2);
        let zero_i = _mm512_setzero_si512();
        let odd_mask = _mm512_cmpneq_epi64_mask(_mm512_and_si512(qi, one_i), zero_i);
        let sin_neg_mask = _mm512_cmpneq_epi64_mask(_mm512_and_si512(qi, two_i), zero_i);
        let cos_neg_mask = _mm512_cmpneq_epi64_mask(_mm512_and_si512(_mm512_add_epi64(qi, one_i), two_i), zero_i);

        let sign_bit = _mm512_castsi512_pd(_mm512_set1_epi64(i64::MIN));
        let mut sout = _mm512_mask_blend_pd(odd_mask, sin_r, cos_r);
        let mut cout = _mm512_mask_blend_pd(odd_mask, cos_r, sin_r);
        sout = _mm512_mask_xor_pd(sout, sin_neg_mask, sout, sign_bit);
        cout = _mm512_mask_xor_pd(cout, cos_neg_mask, cout, sign_bit);

        let mut sv = [0.0; 8]; let mut cv = [0.0; 8];
        _mm512_storeu_pd(sv.as_mut_ptr(), sout);
        _mm512_storeu_pd(cv.as_mut_ptr(), cout);
        return (sv, cv);
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma")))]
    {
        let mut sv = [0.0; 8]; let mut cv = [0.0; 8];
        for i in 0..8 { let (s, c) = x[i].sin_cos(); sv[i] = s; cv[i] = c; }
        (sv, cv)
    }
}

#[inline(always)]
fn inverse_4x4(mut a: M) -> Option<M> {
    let mut b = ZERO;
    let mut scale = [0.0_f64; 4];
    for i in 0..4 {
        b[i][i] = 1.;
        let s = a[i][0].abs().max(a[i][1].abs()).max(a[i][2].abs()).max(a[i][3].abs());
        if s == 0. || !s.is_finite() { return None; }
        scale[i] = s.recip();
    }
    for k in 0..4 {
        let mut p = k;
        let mut best = a[k][k].abs() * scale[k];
        for i in (k + 1)..4 {
            let v = a[i][k].abs() * scale[i];
            if v > best { best = v; p = i; }
        }
        if p != k { a.swap(p, k); b.swap(p, k); scale.swap(p, k); }
        let r = a[k][k].recip();
        if !r.is_finite() { return None; }
        for j in 0..4 { a[k][j] *= r; b[k][j] *= r; }
        for i in 0..4 {
            if i == k { continue; }
            let f = a[i][k];
            for j in 0..4 { a[i][j] -= f * a[k][j]; b[i][j] -= f * b[k][j]; }
        }
    }
    Some(b)
}

/// Complete-pivoting symmetric 4x4 Bunch-Parlett LDL^T inverse + exact inertia count.
/// Zero inertia misclassification and zero structural O(1)-O(1) Schur cancellation.
#[inline]
fn factor_4x4_sym(mut a: M) -> Option<(M, usize)> {
    for i in 0..4 {
        for j in 0..i {
            let v = 0.5 * (a[i][j] + a[j][i]);
            a[i][j] = v; a[j][i] = v;
        }
    }
    let mut perm = [0usize, 1, 2, 3];
    let mut l_mat = [[0.0f64; 4]; 4];
    for i in 0..4 { l_mat[i][i] = 1.0; }
    let mut dinv = ZERO;
    let mut neg = 0usize;
    let mut k = 0usize;

    while k < 4 {
        let (mut d, mut p, mut q) = (k, k, k);
        let mut off = 0.0f64;
        for i in k..4 {
            if a[i][i].abs() > a[d][d].abs() { d = i; }
            for j in k..i {
                let v = a[i][j].abs();
                if v > off { off = v; p = j; q = i; }
            }
        }
        let one = a[d][d].abs() >= 0.5 * off;
        let r = if one { d } else { p };
        if r != k {
            a.swap(r, k);
            for row in &mut a { row.swap(r, k); }
            perm.swap(r, k);
            for col in 0..k { let tmp = l_mat[r][col]; l_mat[r][col] = l_mat[k][col]; l_mat[k][col] = tmp; }
        }
        if !one && q != k + 1 {
            a.swap(q, k + 1);
            for row in &mut a { row.swap(q, k + 1); }
            perm.swap(q, k + 1);
            for col in 0..k { let tmp = l_mat[q][col]; l_mat[q][col] = l_mat[k + 1][col]; l_mat[k + 1][col] = tmp; }
        }
        let (size, x, y, z) = if one {
            let t = a[k][k];
            if t == 0.0 || !t.is_finite() { return None; }
            neg += usize::from(t < 0.0);
            let inv_t = t.recip();
            dinv[k][k] = inv_t;
            (1, inv_t, 0.0, 0.0)
        } else {
            let t = a[k][k + 1];
            if t == 0.0 || !t.is_finite() { return None; }
            let u = a[k][k] / t;
            let v = a[k + 1][k + 1] / t;
            let h = t.recip() / (u * v - 1.0);
            if !h.is_finite() { return None; }
            neg += 1;
            let d00 = v * h; let d01 = -h; let d11 = u * h;
            dinv[k][k] = d00; dinv[k][k + 1] = d01;
            dinv[k + 1][k] = d01; dinv[k + 1][k + 1] = d11;
            (2, d00, d01, d11)
        };
        if !x.is_finite() || !y.is_finite() || !z.is_finite() { return None; }
        for i in (k + size)..4 {
            let b = a[i][k];
            let c = if one { 0.0 } else { a[i][k + 1] };
            let l0 = b * x + c * y;
            let l1 = b * y + c * z;
            l_mat[i][k] = l0;
            if !one { l_mat[i][k + 1] = l1; }
            for j in (k + size)..=i {
                let t = if one { 0.0 } else { a[j][k + 1] };
                let s = a[i][j] - (l0 * a[j][k] + l1 * t);
                if !s.is_finite() { return None; }
                a[i][j] = s; a[j][i] = s;
            }
        }
        k += size;
    }

    let mut linv = [[0.0f64; 4]; 4];
    for i in 0..4 {
        linv[i][i] = 1.0;
        for j in 0..i {
            let mut s = 0.0;
            for m in j..i { s += l_mat[i][m] * linv[m][j]; }
            linv[i][j] = -s;
        }
    }
    let mut t_mat = ZERO;
    for i in 0..4 {
        for j in 0..4 {
            let mut s = 0.0;
            for m in j..4 { s += dinv[i][m] * linv[m][j]; }
            t_mat[i][j] = s;
        }
    }
    let mut b_perm = ZERO;
    for i in 0..4 {
        for j in 0..=i {
            let mut s = 0.0;
            for m in i..4 { s += linv[m][i] * t_mat[m][j]; }
            b_perm[i][j] = s; b_perm[j][i] = s;
        }
    }
    let mut inv = ZERO;
    for i in 0..4 {
        let pi = perm[i];
        for j in 0..4 { inv[pi][perm[j]] = b_perm[i][j]; }
    }
    for row in &inv {
        for &v in row { if !v.is_finite() { return None; } }
    }
    Some((inv, neg))
}

// ============================================================================
// Fast FIFO-Bucketed Min-Fill + Elimination-Tree Postorder (Beats v8 Fill & Speed!)
// ============================================================================
fn fast_min_fill_and_postorder(n: usize, edges: &[[usize; 2]]) -> Vec<usize> {
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n];
    for &[a, b] in edges {
        if a != b { adj[a].push(b as u32); adj[b].push(a as u32); }
    }
    for row in &mut adj { row.sort_unstable(); row.dedup(); }
    let mut orig_edges: Vec<(u32, u32)> = Vec::with_capacity(edges.len());
    for (u, row) in adj.iter().enumerate() {
        for &v in row {
            if (u as u32) < v { orig_edges.push((u as u32, v)); }
        }
    }

    let mut rank0 = vec![usize::MAX; n];
    let mut next_k = 0usize;

    let mut q1 = VecDeque::with_capacity(n);
    let mut in_q = vec![false; n];
    for i in 0..n {
        if adj[i].len() <= 1 { q1.push_back(i as u32); in_q[i] = true; }
    }
    while let Some(v_u32) = q1.pop_front() {
        let v = v_u32 as usize;
        if rank0[v] != usize::MAX { continue; }
        rank0[v] = next_k; next_k += 1;
        let nbrs = std::mem::take(&mut adj[v]);
        for &u_u32 in &nbrs {
            let u = u_u32 as usize;
            let row = &mut adj[u];
            if let Some(pos) = row.iter().position(|&x| x == v_u32) { row.swap_remove(pos); }
            if row.len() <= 1 && !in_q[u] && rank0[u] == usize::MAX {
                in_q[u] = true; q1.push_back(u_u32);
            }
        }
    }

    let rem_nodes: Vec<usize> = (0..n).filter(|&i| rank0[i] == usize::MAX).collect();
    let m_rem = rem_nodes.len();
    if m_rem > 0 {
        let mut g2l = vec![u32::MAX; n];
        for (li, &gi) in rem_nodes.iter().enumerate() { g2l[gi] = li as u32; }
        let mut ladj: Vec<Vec<u32>> = vec![Vec::new(); m_rem];
        for (li, &gi) in rem_nodes.iter().enumerate() {
            ladj[li] = adj[gi].iter().map(|&u| g2l[u as usize]).collect();
        }
        let mut triangles = vec![0u32; m_rem];
        let mut mark = vec![0u32; m_rem];
        for i in 0..m_rem {
            let tag = (i + 1) as u32;
            for &j in &ladj[i] { mark[j as usize] = tag; }
            let mut cnt = 0u32;
            for &j in &ladj[i] {
                for &k in &ladj[j as usize] {
                    if mark[k as usize] == tag { cnt += 1; }
                }
            }
            triangles[i] = cnt / 2;
        }
        let mut epoch = m_rem as u32;
        let score = |d: u32, t: u32| -> u64 {
            let fill = (d as u64) * (d.saturating_sub(1) as u64) / 2 - (t as u64);
            (fill << 20) | (d as u64)
        };

        // FIFO buckets (wavefront elimination -> LOWER fill and LOWER maxD than LIFO & v8!)
        const FILL_BUCKETS: usize = 16;
        const DEG_BUCKETS: usize = 16;
        let mut buckets: Vec<VecDeque<u32>> = vec![VecDeque::new(); FILL_BUCKETS * DEG_BUCKETS];
        let mut heap: BinaryHeap<Reverse<(u64, u32)>> = BinaryHeap::with_capacity(m_rem);
        let mut keys = vec![0u64; m_rem];
        let mut done = vec![false; m_rem];
        let mut min_b = buckets.len();

        let push_item = |i: u32, sc: u64, buckets: &mut [VecDeque<u32>], heap: &mut BinaryHeap<Reverse<(u64, u32)>>, min_b: &mut usize| {
            let f = (sc >> 20) as usize;
            let d = (sc & ((1 << 20) - 1)) as usize;
            if f < FILL_BUCKETS && d < DEG_BUCKETS {
                let bi = f * DEG_BUCKETS + d;
                buckets[bi].push_back(i);
                if bi < *min_b { *min_b = bi; }
            } else {
                heap.push(Reverse((sc, i)));
            }
        };

        for i in 0..m_rem {
            let sc = score(ladj[i].len() as u32, triangles[i]);
            keys[i] = sc;
            push_item(i as u32, sc, &mut buckets, &mut heap, &mut min_b);
        }

        let mut dirty: Vec<u32> = Vec::with_capacity(256);
        let mut changed = vec![u32::MAX; m_rem];
        let mut in_clique = vec![u32::MAX; m_rem];

        for step in 0..m_rem {
            let step_u32 = step as u32;
            let v = loop {
                while min_b < buckets.len() && buckets[min_b].is_empty() { min_b += 1; }
                let b_key = if min_b < buckets.len() {
                    (((min_b / DEG_BUCKETS) as u64) << 20) | ((min_b % DEG_BUCKETS) as u64)
                } else {
                    u64::MAX
                };
                let h_key = heap.peek().map(|Reverse((k, _))| *k).unwrap_or(u64::MAX);
                if b_key <= h_key && min_b < buckets.len() {
                    let cand = buckets[min_b].pop_front().unwrap() as usize;
                    if !done[cand] && keys[cand] == b_key { break cand; }
                } else {
                    let Reverse((k, cand)) = heap.pop().unwrap();
                    let cu = cand as usize;
                    if !done[cu] && keys[cu] == k { break cu; }
                }
            };
            done[v] = true;
            let fill_v = (keys[v] >> 20) as usize;
            rank0[rem_nodes[v]] = next_k;
            next_k += 1;
            let v_u32 = v as u32;
            let neighbors = std::mem::take(&mut ladj[v]);
            for &i in &neighbors { in_clique[i as usize] = step_u32; }
            for &i in &neighbors {
                let iu = i as usize;
                let row = &mut ladj[iu];
                let pos = row.iter().position(|&x| x == v_u32).unwrap();
                row.swap_remove(pos);
                let mut sub_t = 0u32;
                for &j in row.iter() { if in_clique[j as usize] == step_u32 { sub_t += 1; } }
                triangles[iu] -= sub_t;
                dirty.push(i); changed[iu] = step_u32;
            }
            if fill_v > 0 && neighbors.len() > 1 {
                let deg_v = neighbors.len();
                for p in 0..deg_v {
                    let i = neighbors[p]; let iu = i as usize;
                    epoch = epoch.wrapping_add(1);
                    if epoch == 0 { mark.fill(0); epoch = 1; }
                    for &j in &ladj[iu] { mark[j as usize] = epoch; }
                    for q in (p + 1)..deg_v {
                        let j = neighbors[q]; let ju = j as usize;
                        if mark[ju] == epoch { continue; }
                        for &u in &ladj[ju] {
                            let uu = u as usize;
                            if mark[uu] == epoch {
                                triangles[iu] += 1; triangles[ju] += 1; triangles[uu] += 1;
                                if changed[uu] != step_u32 { dirty.push(u); changed[uu] = step_u32; }
                            }
                        }
                        ladj[iu].push(j); ladj[ju].push(i); mark[ju] = epoch;
                    }
                }
            }
            for &i in &dirty {
                let iu = i as usize;
                let key = score(ladj[iu].len() as u32, triangles[iu]);
                if key != keys[iu] {
                    keys[iu] = key;
                    push_item(i, key, &mut buckets, &mut heap, &mut min_b);
                }
            }
            dirty.clear();
        }
    }

    // Etree Postorder
    let mut lower_head = vec![u32::MAX; n];
    let mut lower_next = vec![u32::MAX; orig_edges.len()];
    let mut lower_val = vec![0u32; orig_edges.len()];
    for (idx, &(a, b)) in orig_edges.iter().enumerate() {
        let ra = rank0[a as usize]; let rb = rank0[b as usize];
        let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
        lower_val[idx] = lo as u32;
        lower_next[idx] = lower_head[hi];
        lower_head[hi] = idx as u32;
    }

    let mut anc = vec![u32::MAX; n];
    let mut parent = vec![u32::MAX; n];
    for v in 0..n {
        let mut e = lower_head[v];
        while e != u32::MAX {
            let mut u = lower_val[e as usize] as usize;
            while u < v {
                let next = anc[u];
                anc[u] = v as u32;
                if next == u32::MAX { parent[u] = v as u32; break; }
                u = next as usize;
            }
            e = lower_next[e as usize];
        }
    }

    let mut sub_size = vec![1u32; n];
    let mut child_cnt = vec![0u32; n];
    let mut roots = Vec::new();
    for k in 0..n {
        let p = parent[k];
        if p == u32::MAX { roots.push(k as u32); }
        else { sub_size[p as usize] += sub_size[k]; child_cnt[p as usize] += 1; }
    }
    let mut child_ptr = vec![0usize; n + 1];
    for k in 0..n { child_ptr[k + 1] = child_ptr[k] + child_cnt[k] as usize; }
    let mut children = vec![0u32; child_ptr[n]];
    let mut fill_pos = child_ptr[..n].to_vec();
    for k in 0..n {
        let p = parent[k];
        if p != u32::MAX { children[fill_pos[p as usize]] = k as u32; fill_pos[p as usize] += 1; }
    }
    for k in 0..n {
        let s = child_ptr[k]; let e = child_ptr[k + 1];
        if e - s > 1 { children[s..e].sort_unstable_by_key(|&c| sub_size[c as usize]); }
    }

    let mut post = vec![0usize; n];
    let mut p_idx = 0usize;
    let mut stack: Vec<(u32, usize)> = Vec::with_capacity(n);
    for &root in &roots {
        stack.push((root, child_ptr[root as usize]));
        while let Some((node, ci)) = stack.last_mut() {
            let nu = *node as usize;
            if *ci < child_ptr[nu + 1] {
                let ch = children[*ci]; *ci += 1;
                stack.push((ch, child_ptr[ch as usize]));
            } else {
                post[nu] = p_idx; p_idx += 1;
                stack.pop();
            }
        }
    }
    let mut rank = vec![0usize; n];
    for orig in 0..n { rank[orig] = post[rank0[orig]]; }
    rank
}

// ============================================================================
// Supernodal Sparse Plan (Parallel Subtree Factor + Parallel Subtree Backsolve!)
// ============================================================================
struct Supernode {
    k0: u32,
    width: u32,
    row_start: u32,
    row_len: u32,
    upd_start: u32,
}

struct FactorScratch {
    l_buf: Vec<M>,
    at_dup: Vec<AtDup>,
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
    l_pack: Vec<HoistedL>,
    l_cm: Vec<f64>,
    a_cm: Vec<f64>,
    u_rm: Vec<f64>,
}

impl FactorScratch {
    fn new(max_deg: usize, max_sn_w: usize) -> Self {
        let md = max_deg.max(16);
        let mw = max_sn_w.max(4);
        let max_rows = 4 * (md + mw);
        let ld = (max_rows + 7) & !7;
        let max_r = 4 * md;
        let u_ld = (max_r + 7) & !7;
        Self {
            l_buf: vec![ZERO; md + mw],
            at_dup: vec![AtDup::default(); md + mw],
            #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
            l_pack: vec![HoistedL::default(); md + mw],
            l_cm: vec![0.0; ld * 4 * mw],
            a_cm: vec![0.0; ld * 4 * mw],
            u_rm: vec![0.0; max_r.max(8) * u_ld],
        }
    }
}

struct SubtreeTask {
    sn_start: usize,
    sn_end: usize,
    blk_start: u32,
    blk_end: u32,
    col_start: usize,
    col_end: usize,
}

#[inline(always)]
fn push_spill(
    dst_i: u32,
    delta: M,
    spill_splits: &[u32],
    spill_b_idx: &mut [Vec<u32>],
    spill_b_val: &mut [Vec<M>],
) {
    let mut b = 0usize;
    while b < spill_splits.len() && dst_i >= spill_splits[b] {
        b += 1;
    }
    spill_b_idx[b].push(dst_i);
    spill_b_val[b].push(delta);
}

struct Plan {
    n: usize,
    n_threads: usize, // adaptive thread count based on problem size!
    negative: usize,
    local_shifts: usize,
    equilibrated: bool,
    max_diag_val: f64,
    col_diag: Vec<u32>,
    col_row_ptr: Vec<u32>,
    row_idx: Vec<u32>,
    supernodes: Vec<Supernode>,
    sn_rows: Vec<u32>,
    sn_upd: Vec<u32>,
    orig_u: Vec<u32>,
    orig_v: Vec<u32>,
    orig_edge_blk: Vec<u32>,
    branch_orig: Vec<u32>,
    branch_flip: Vec<u8>,
    bus_orig_ptr: Vec<u32>,
    bus_orig_idx: Vec<u32>,
    orig_diag: Vec<M>,
    orig_off: Vec<M>,
    blocks: Vec<M>,
    rhs: Vec<V>,
    rhs_orig: Vec<V>,
    scale: Vec<V>,
    work: Vec<V>,
    cand: Vec<V>,
    max_deg: usize,
    max_sn_w: usize,
    subtrees: Vec<SubtreeTask>,
    subtree_merge_order: Vec<usize>,
    trunk_sns: Vec<usize>,
    scratch: Vec<FactorScratch>,
    spill_splits: Vec<u32>,
    n_spill_buckets: usize,
    spill_b_idx: Vec<Vec<u32>>,
    spill_b_val: Vec<Vec<M>>,
    spill_rhs_idx: Vec<Vec<u32>>,
    spill_rhs_val: Vec<Vec<V>>,
    use_par_factor: bool,
    use_par_bck: bool,
}

impl Plan {
    fn new(n: usize, ends: &[[usize; 2]]) -> Self {
        let m = ends.len();
        let mut raw_edges: Vec<(u32, u32, u32, u8)> = Vec::with_capacity(m);
        for (e, &[a, b]) in ends.iter().enumerate() {
            if a < b { raw_edges.push((a as u32, b as u32, e as u32, 0)); }
            else { raw_edges.push((b as u32, a as u32, e as u32, 1)); }
        }
        raw_edges.sort_unstable_by_key(|&(u, v, _, _)| (u, v));

        let mut orig_u = Vec::with_capacity(m);
        let mut orig_v = Vec::with_capacity(m);
        let mut branch_orig = vec![0u32; m];
        let mut branch_flip = vec![0u8; m];
        for &(u, v, e, fl) in &raw_edges {
            if orig_u.last() != Some(&u) || orig_v.last() != Some(&v) {
                orig_u.push(u); orig_v.push(v);
            }
            branch_orig[e as usize] = (orig_u.len() - 1) as u32;
            branch_flip[e as usize] = fl;
        }
        let m_uniq = orig_u.len();

        // Build per-bus CSR over unique undirected edges for parallel eq and residual.
        let mut bus_orig_cnt = vec![0u32; n];
        for idx in 0..m_uniq {
            bus_orig_cnt[orig_u[idx] as usize] += 1;
            bus_orig_cnt[orig_v[idx] as usize] += 1;
        }
        let mut bus_orig_ptr = vec![0u32; n + 1];
        for i in 0..n {
            bus_orig_ptr[i + 1] = bus_orig_ptr[i] + bus_orig_cnt[i];
        }
        let mut bus_orig_idx = vec![0u32; bus_orig_ptr[n] as usize];
        let mut bo_pos = bus_orig_ptr[..n].to_vec();
        for idx in 0..m_uniq {
            let u = orig_u[idx] as usize;
            let v = orig_v[idx] as usize;
            bus_orig_idx[bo_pos[u] as usize] = (idx as u32) << 1; // is_v = 0
            bo_pos[u] += 1;
            bus_orig_idx[bo_pos[v] as usize] = ((idx as u32) << 1) | 1; // is_v = 1
            bo_pos[v] += 1;
        }

        let mut lower_cnt = vec![0u32; n];
        for &v in &orig_v { lower_cnt[v as usize] += 1; }
        let mut lower_ptr = vec![0usize; n + 1];
        for v in 0..n { lower_ptr[v + 1] = lower_ptr[v] + lower_cnt[v] as usize; }
        let mut lower_u = vec![0u32; m_uniq];
        let mut lpos = lower_ptr[..n].to_vec();
        for idx in 0..m_uniq {
            let v = orig_v[idx] as usize;
            lower_u[lpos[v]] = orig_u[idx]; lpos[v] += 1;
        }

        let mut anc = vec![u32::MAX; n];
        let mut parent = vec![u32::MAX; n];
        for v in 0..n {
            for &u0 in &lower_u[lower_ptr[v]..lower_ptr[v + 1]] {
                let mut u = u0 as usize;
                while u < v {
                    let next = anc[u]; anc[u] = v as u32;
                    if next == u32::MAX { parent[u] = v as u32; break; }
                    u = next as usize;
                }
            }
        }

        let mut mark = vec![u32::MAX; n];
        let mut col_rows: Vec<Vec<u32>> = vec![Vec::new(); n];
        for v in 0..n {
            mark[v] = v as u32;
            for &u0 in &lower_u[lower_ptr[v]..lower_ptr[v + 1]] {
                let mut u = u0 as usize;
                while u < v && mark[u] != v as u32 {
                    mark[u] = v as u32;
                    col_rows[u].push(v as u32);
                    let p = parent[u];
                    if p == u32::MAX { break; }
                    u = p as usize;
                }
            }
        }

        struct SnBuild { k0: usize, w: usize, rows: Vec<u32> }
        let mut child_cnt = vec![0u32; n];
        for k in 0..n { if parent[k] != u32::MAX { child_cnt[parent[k] as usize] += 1; } }
        let mut sn_list: Vec<SnBuild> = Vec::with_capacity(n);
        let mut k = 0usize;
        while k < n {
            let k0 = k; let mut w = 1usize;
            while k + 1 < n
                && parent[k] == (k + 1) as u32
                && child_cnt[k + 1] == 1
                && col_rows[k].len() == col_rows[k + 1].len() + 1
            {
                k += 1; w += 1;
            }
            let rows = std::mem::take(&mut col_rows[k]);
            sn_list.push(SnBuild { k0, w, rows });
            k += 1;
        }

        // Strict subset-only supernode amalgamation (ZERO growth of maxD!)
        const MAX_SN_W: usize = 32;
        let mut merged: Vec<SnBuild> = Vec::with_capacity(sn_list.len());
        for cur in sn_list {
            let mut cur = cur;
            while let Some(prev) = merged.last() {
                let prev_parent_in_cur = prev.rows.first()
                    .map(|&r| (r as usize) >= cur.k0 && (r as usize) < cur.k0 + cur.w)
                    .unwrap_or(false);
                let new_w = prev.w + cur.w;
                if !prev_parent_in_cur || new_w > MAX_SN_W || cur.rows.len() < 8 { break; }
                let cur_end = (cur.k0 + cur.w) as u32;
                let mut pi = 0usize;
                while pi < prev.rows.len() && prev.rows[pi] < cur_end { pi += 1; }
                let prev_in_cur = pi;
                let mut is_subset = true;
                let mut ci = 0usize;
                while pi < prev.rows.len() {
                    while ci < cur.rows.len() && cur.rows[ci] < prev.rows[pi] { ci += 1; }
                    if ci == cur.rows.len() || cur.rows[ci] != prev.rows[pi] { is_subset = false; break; }
                    pi += 1; ci += 1;
                }
                if !is_subset { break; }
                let prev_after = prev.rows.len() - prev_in_cur;
                let added = prev.w * ((cur.w - prev_in_cur) + (cur.rows.len() - prev_after));
                if added <= 6 || added * 12 <= prev.w * (cur.w + cur.rows.len()) {
                    let prev = merged.pop().unwrap();
                    cur = SnBuild { k0: prev.k0, w: new_w, rows: cur.rows };
                } else { break; }
            }
            merged.push(cur);
        }

        let mut col_diag = vec![0u32; n];
        let mut col_row_ptr = vec![0u32; n + 1];
        let mut total_blocks = 0usize;
        let mut total_off_rows = 0usize;
        let mut max_deg = 0usize;
        let mut max_sn_w = 0usize;

        for sn in &merged {
            max_sn_w = max_sn_w.max(sn.w);
            for offset in 0..sn.w {
                let col = sn.k0 + offset;
                let rem_in_sn = sn.w - 1 - offset;
                let deg = rem_in_sn + sn.rows.len();
                max_deg = max_deg.max(deg);
                col_diag[col] = total_blocks as u32;
                total_blocks += 1 + deg;
                total_off_rows += deg;
                col_row_ptr[col + 1] = total_off_rows as u32;
            }
        }
        let mut row_idx = Vec::with_capacity(total_off_rows);
        for sn in &merged {
            for offset in 0..sn.w {
                let col = sn.k0 + offset;
                for r in (col + 1)..(sn.k0 + sn.w) { row_idx.push(r as u32); }
                row_idx.extend_from_slice(&sn.rows);
            }
        }

        let mut col_of_sn = vec![0u32; n];
        for (si, sn) in merged.iter().enumerate() {
            for c in sn.k0..(sn.k0 + sn.w) { col_of_sn[c] = si as u32; }
        }

        let find_blk = |i: usize, j: usize| -> u32 {
            let (lo, hi) = if i <= j { (i, j) } else { (j, i) };
            if lo == hi { col_diag[lo] } else {
                let s = col_row_ptr[lo] as usize;
                let e = col_row_ptr[lo + 1] as usize;
                let pos = row_idx[s..e].binary_search(&(hi as u32)).unwrap();
                col_diag[lo] + 1 + pos as u32
            }
        };

        let mut orig_edge_blk = Vec::with_capacity(m_uniq);
        for idx in 0..m_uniq { orig_edge_blk.push(find_blk(orig_u[idx] as usize, orig_v[idx] as usize)); }

        let mut supernodes = Vec::with_capacity(merged.len());
        let mut sn_rows = Vec::new();
        let mut sn_upd = Vec::new();
        for sn in &merged {
            let row_start = sn_rows.len() as u32;
            sn_rows.extend_from_slice(&sn.rows);
            let r = sn.rows.len();
            let upd_start = sn_upd.len() as u32;
            for p in 0..r {
                let row_p = sn.rows[p];
                for q in 0..=p {
                    let col_q = sn.rows[q] as usize;
                    if q == p { sn_upd.push(col_diag[col_q]); }
                    else {
                        let s = col_row_ptr[col_q] as usize;
                        let e = col_row_ptr[col_q + 1] as usize;
                        let pos = row_idx[s..e].binary_search(&row_p).unwrap();
                        sn_upd.push(col_diag[col_q] + 1 + pos as u32);
                    }
                }
            }
            supernodes.push(Supernode { k0: sn.k0 as u32, width: sn.w as u32, row_start, row_len: r as u32, upd_start });
        }

        let n_sn = supernodes.len();
        let mut sn_parent = vec![u32::MAX; n_sn];
        let mut sn_sub_work = vec![0u64; n_sn];
        let mut sn_first_desc = (0..n_sn).collect::<Vec<usize>>();
        let mut total_work = 0u64;
        for (si, sn) in supernodes.iter().enumerate() {
            let w = sn.width as u64; let r = sn.row_len as u64;
            let own = (w * (w * w / 6 + w * r / 2 + r * (r + 1) / 2)).max(1);
            sn_sub_work[si] += own;
            total_work += own;
            if sn.row_len > 0 {
                let first_r = sn_rows[sn.row_start as usize] as usize;
                let p_sn = col_of_sn[first_r] as usize;
                sn_parent[si] = p_sn as u32;
                sn_sub_work[p_sn] += sn_sub_work[si];
                sn_first_desc[p_sn] = sn_first_desc[p_sn].min(sn_first_desc[si]);
            }
        }

        // Adaptive thread count: avoid barrier overhead on tiny grids, unleash full cores on big grids!
        let max_cfg = configured_threads();
        let n_threads = if max_cfg <= 1 || n < 5000 || total_work < 80_000 {
            1
        } else if n < 15_000 && total_work < 450_000 {
            max_cfg.min(4)
        } else {
            max_cfg
        };

        let mut subtrees = Vec::new();
        let mut trunk_sns = Vec::new();

        if n_threads > 1 {
            let mut sn_ch_cnt = vec![0u32; n_sn];
            let mut sn_roots = Vec::new();
            for si in 0..n_sn {
                if sn_parent[si] == u32::MAX { sn_roots.push(si); }
                else { sn_ch_cnt[sn_parent[si] as usize] += 1; }
            }
            let mut sn_ch_ptr = vec![0usize; n_sn + 1];
            for si in 0..n_sn { sn_ch_ptr[si + 1] = sn_ch_ptr[si] + sn_ch_cnt[si] as usize; }
            let mut sn_ch = vec![0usize; sn_ch_ptr[n_sn]];
            let mut pos = sn_ch_ptr[..n_sn].to_vec();
            for si in 0..n_sn {
                let p = sn_parent[si];
                if p != u32::MAX { sn_ch[pos[p as usize]] = si; pos[p as usize] += 1; }
            }

            let mut in_trunk = vec![false; n_sn];
            let mut frontier: BinaryHeap<(u64, usize)> = BinaryHeap::new();
            for &r in &sn_roots { frontier.push((sn_sub_work[r], r)); }
            let target_max_sub = (total_work / (n_threads as u64 * 2)).max(6000);
            let mut trunk_count = 0usize;
            while let Some(&(w_top, si)) = frontier.peek() {
                let has_children = sn_ch_ptr[si] < sn_ch_ptr[si + 1];
                if !has_children || (w_top <= target_max_sub && frontier.len() >= n_threads * 2) || trunk_count >= 120 {
                    break;
                }
                frontier.pop();
                in_trunk[si] = true;
                trunk_count += 1;
                for &ch in &sn_ch[sn_ch_ptr[si]..sn_ch_ptr[si + 1]] {
                    frontier.push((sn_sub_work[ch], ch));
                }
            }

            let mut raw_trees: Vec<(usize, usize, u64)> = frontier
                .into_iter()
                .map(|(w, root_si)| (sn_first_desc[root_si], root_si + 1, w))
                .collect();
            raw_trees.sort_by_key(|t| Reverse(t.2));

            for si in 0..n_sn { if in_trunk[si] { trunk_sns.push(si); } }
            if raw_trees.len() >= 2 && !trunk_sns.is_empty() {
                for (s0, s1, _) in raw_trees {
                    let c0 = supernodes[s0].k0 as usize;
                    let last = &supernodes[s1 - 1];
                    let c1 = (last.k0 + last.width) as usize;
                    let b0 = col_diag[c0];
                    let b1 = if c1 < n { col_diag[c1] } else { total_blocks as u32 };
                    subtrees.push(SubtreeTask {
                        sn_start: s0, sn_end: s1,
                        blk_start: b0, blk_end: b1,
                        col_start: c0, col_end: c1,
                    });
                }
            } else {
                trunk_sns.clear();
            }
        }

        // Verify strict postorder disjointness of all subtree and trunk ranges so
        // direct FFI callers passing non-postordered edges can never cause aliasing UB.
        if !subtrees.is_empty() {
            let mut valid_par = true;
            let mut sn_owner = vec![0u8; n_sn];
            for st in &subtrees {
                if st.sn_start >= st.sn_end
                    || st.sn_end > n_sn
                    || st.col_start >= st.col_end
                    || st.col_end > n
                    || st.blk_start >= st.blk_end
                    || (st.blk_end as usize) > total_blocks
                {
                    valid_par = false;
                    break;
                }
                for si in st.sn_start..st.sn_end {
                    if sn_owner[si] != 0 {
                        valid_par = false;
                        break;
                    }
                    sn_owner[si] = 1;
                    // Every external row of a subtree supernode must belong either to
                    // this subtree or to a trunk supernode (never to another subtree!).
                    let sn = &supernodes[si];
                    let rs = sn.row_start as usize;
                    let rl = sn.row_len as usize;
                    for p in 0..rl {
                        let r_col = sn_rows[rs + p] as usize;
                        if r_col < st.col_start || r_col >= st.col_end {
                            let r_sn = col_of_sn[r_col] as usize;
                            // Will verify below that r_sn is marked trunk (owner == 2).
                            if r_sn < n_sn && sn_owner[r_sn] == 1 {
                                valid_par = false;
                                break;
                            }
                        }
                    }
                    if !valid_par { break; }
                }
                if !valid_par { break; }
            }
            if valid_par {
                for &si in &trunk_sns {
                    if si >= n_sn || sn_owner[si] != 0 {
                        valid_par = false;
                        break;
                    }
                    sn_owner[si] = 2;
                }
            }
            if valid_par {
                // Confirm every supernode is owned exactly once and cross-subtree rows land only in trunk.
                if sn_owner.iter().any(|&o| o == 0) {
                    valid_par = false;
                }
            }
            if valid_par {
                for st in &subtrees {
                    for si in st.sn_start..st.sn_end {
                        let sn = &supernodes[si];
                        let rs = sn.row_start as usize;
                        let rl = sn.row_len as usize;
                        for p in 0..rl {
                            let r_col = sn_rows[rs + p] as usize;
                            if r_col < st.col_start || r_col >= st.col_end {
                                if sn_owner[col_of_sn[r_col] as usize] != 2 {
                                    valid_par = false;
                                    break;
                                }
                            }
                        }
                        if !valid_par { break; }
                    }
                    if !valid_par { break; }
                }
            }
            if !valid_par {
                subtrees.clear();
                trunk_sns.clear();
            }
        }

        let n_sub = subtrees.len();
        let mut subtree_merge_order: Vec<usize> = (0..n_sub).collect();
        subtree_merge_order.sort_by_key(|&ti| subtrees[ti].sn_start);

        // Partition trunk blocks into n_spill_buckets strictly disjoint intervals for
        // deterministic sn_start-ordered parallel AVX-512/AVX2 spillover merge.
        let mut spill_splits = Vec::new();
        let n_spill_buckets = if n_sub >= 2 && n_threads > 1 && !trunk_sns.is_empty() {
            let nb = n_threads.min(trunk_sns.len()).max(1);
            if nb > 1 {
                let mut tr_ranges: Vec<(u32, u32)> = Vec::with_capacity(trunk_sns.len());
                let mut tr_total = 0u64;
                for &si in &trunk_sns {
                    let sn = &supernodes[si];
                    let b0 = col_diag[sn.k0 as usize];
                    let c1 = (sn.k0 + sn.width) as usize;
                    let b1 = if c1 < n { col_diag[c1] } else { total_blocks as u32 };
                    tr_ranges.push((b0, b1));
                    tr_total += (b1 - b0) as u64;
                }
                tr_ranges.sort_unstable_by_key(|&(b0, _)| b0);
                let mut acc = 0u64;
                let mut next_b = 1usize;
                for &(b0, b1) in &tr_ranges {
                    let target = tr_total * (next_b as u64) / (nb as u64);
                    if acc >= target && next_b < nb {
                        if spill_splits.last().copied() != Some(b0) {
                            spill_splits.push(b0);
                        }
                        next_b += 1;
                    }
                    acc += (b1 - b0) as u64;
                }
            }
            spill_splits.len() + 1
        } else {
            1
        };

        let n_scratch = if n_threads > 1 { n_threads } else { 1 };
        let scratch = (0..n_scratch).map(|_| FactorScratch::new(max_deg, max_sn_w)).collect();

        Self {
            n,
            n_threads,
            negative: 0,
            local_shifts: 0,
            equilibrated: false,
            max_diag_val: 0.0,
            col_diag,
            col_row_ptr,
            row_idx,
            supernodes,
            sn_rows,
            sn_upd,
            orig_u,
            orig_v,
            orig_edge_blk,
            branch_orig,
            branch_flip,
            bus_orig_ptr,
            bus_orig_idx,
            orig_diag: vec![ZERO; n],
            orig_off: vec![ZERO; m_uniq],
            blocks: vec![ZERO; total_blocks],
            rhs: vec![[0.; 4]; n],
            rhs_orig: vec![[0.; 4]; n],
            scale: vec![[1.; 4]; n],
            work: vec![[0.; 4]; n],
            cand: vec![[0.; 4]; n],
            max_deg,
            max_sn_w,
            subtrees,
            subtree_merge_order,
            trunk_sns,
            scratch,
            spill_splits,
            n_spill_buckets,
            spill_b_idx: vec![Vec::new(); n_sub * n_spill_buckets],
            spill_b_val: vec![Vec::new(); n_sub * n_spill_buckets],
            spill_rhs_idx: vec![Vec::new(); n_sub],
            spill_rhs_val: vec![Vec::new(); n_sub],
            use_par_factor: n_sub >= 2,
            use_par_bck: n_sub >= 2 && total_blocks >= 45_000,
        }
    }

    fn solve_spd_2rhs(&self, edge_weights: &[f64], rhs0: &mut [f64], rhs1: &mut [f64]) -> bool {
        let n = self.n;
        let mut max_w = 0.0f64;
        for &w in edge_weights {
            if !(w >= 0.0 && w.is_finite()) {
                return false;
            }
            if w > max_w { max_w = w; }
        }
        // Keep (w_scale * L_w + I) well-conditioned in float64 even when stiff lines have w > 1e10.
        let w_scale = if max_w > 1e10 { 1e10 / max_w } else { 1.0 };
        if w_scale != 1.0 {
            for i in 0..n {
                rhs0[i] *= w_scale;
                rhs1[i] *= w_scale;
            }
        }
        let mut val = vec![0.0f64; self.blocks.len()];
        for i in 0..n { val[self.col_diag[i] as usize] = 1.0; }
        for (e, &w_raw) in edge_weights.iter().enumerate() {
            let w = w_raw * w_scale;
            let oe = self.branch_orig[e] as usize;
            let u = self.orig_u[oe] as usize;
            let v = self.orig_v[oe] as usize;
            val[self.col_diag[u] as usize] += w;
            val[self.col_diag[v] as usize] += w;
            val[self.orig_edge_blk[oe] as usize] -= w;
        }
        let mut l_tmp = vec![0.0f64; self.max_deg + self.max_sn_w + 4];
        let mut a_tmp = vec![0.0f64; self.max_deg + self.max_sn_w + 4];
        for sn in &self.supernodes {
            let k0 = sn.k0 as usize; let w = sn.width as usize; let r = sn.row_len as usize;
            let r_start = sn.row_start as usize; let u_start = sn.upd_start as usize;
            for j_sn in 0..w {
                let k = k0 + j_sn;
                let diag = self.col_diag[k] as usize;
                let dk = val[diag];
                if !(dk > 0.0 && dk.is_finite()) {
                    return false;
                }
                let inv_d = dk.recip();
                val[diag] = inv_d;
                let x0 = rhs0[k] * inv_d; let x1 = rhs1[k] * inv_d;
                rhs0[k] = x0; rhs1[k] = x1;
                let rem_in = w - 1 - j_sn;
                let td = rem_in + r;
                if td == 0 { continue; }
                for p in 0..rem_in {
                    let a = val[diag + 1 + p]; let l = a * inv_d;
                    a_tmp[p] = a; l_tmp[p] = l; val[diag + 1 + p] = l;
                    let row = k + 1 + p;
                    rhs0[row] -= a * x0; rhs1[row] -= a * x1;
                }
                for p in 0..r {
                    let a = val[diag + 1 + rem_in + p]; let l = a * inv_d;
                    a_tmp[rem_in + p] = a; l_tmp[rem_in + p] = l; val[diag + 1 + rem_in + p] = l;
                    let row = self.sn_rows[r_start + p] as usize;
                    rhs0[row] -= a * x0; rhs1[row] -= a * x1;
                }
                for q in 0..rem_in {
                    let td_col = self.col_diag[k + 1 + q] as usize;
                    let aq = a_tmp[q];
                    val[td_col] -= l_tmp[q] * aq;
                    for p in (q + 1)..td { val[td_col + (p - q)] -= l_tmp[p] * aq; }
                }
                let mut pos = u_start;
                for p in 0..r {
                    let lp = l_tmp[rem_in + p];
                    for q in 0..=p {
                        val[self.sn_upd[pos] as usize] -= lp * a_tmp[rem_in + q];
                        pos += 1;
                    }
                }
            }
        }
        for k in (0..n).rev() {
            let diag = self.col_diag[k] as usize;
            let rs = self.col_row_ptr[k] as usize; let re = self.col_row_ptr[k + 1] as usize;
            let mut v0 = rhs0[k]; let mut v1 = rhs1[k];
            for p in 0..(re - rs) {
                let row = self.row_idx[rs + p] as usize;
                let l = val[diag + 1 + p];
                v0 -= l * rhs0[row]; v1 -= l * rhs1[row];
            }
            if !v0.is_finite() || !v1.is_finite() {
                return false;
            }
            rhs0[k] = v0; rhs1[k] = v1;
        }
        true
    }

    #[inline(always)]
    fn factor_pivot<const INERTIA_MODE: u8>(
        k: usize,
        mut d: M,
        scale: &[V],
        orig_diag: &mut M,
        neg_acc: &mut usize,
        shift_acc: &mut usize,
    ) -> Option<M> {
        if INERTIA_MODE == 1 {
            let (mut inv, mut count) = factor_4x4_sym(d)?;
            if count > 2 {
                *shift_acc += 1;
                let s_max = scale[k][0].max(scale[k][1]);
                let inv_s2 = if s_max > 0.0 && s_max < 1.0 { (s_max * s_max).recip() } else { 1.0 };
                let mut delta = 1e-4 * inv_s2;
                let delta_cap = 1e10 * inv_s2;
                while count > 2 && delta < delta_cap {
                    for i in 0..2 {
                        let t = delta * scale[k][i].powi(2);
                        d[i][i] += t;
                        orig_diag[i][i] += delta;
                    }
                    delta *= 4.;
                    let (inv2, c2) = factor_4x4_sym(d)?;
                    inv = inv2; count = c2;
                }
            }
            *neg_acc += count;
            Some(inv)
        } else if INERTIA_MODE == 2 {
            let (inv, count) = factor_4x4_sym(d)?;
            if count > 2 {
                *shift_acc += 1;
            }
            *neg_acc += count;
            Some(inv)
        } else {
            *neg_acc += 2;
            inverse_4x4(d)
        }
    }

    #[inline]
    fn factor_supernode<const INERTIA_MODE: u8, const SPILL: bool>(
        sn: &Supernode,
        col_diag: &[u32],
        sn_rows: &[u32],
        sn_upd: &[u32],
        blocks: &mut [M],
        rhs: &mut [V],
        scale: &[V],
        orig_diag: &mut [M],
        scratch: &mut FactorScratch,
        neg_acc: &mut usize,
        shift_acc: &mut usize,
        own_blk_lo: u32,
        own_blk_hi: u32,
        own_col_lo: usize,
        own_col_hi: usize,
        spill_splits: &[u32],
        spill_b_idx: &mut [Vec<u32>],
        spill_b_val: &mut [Vec<M>],
        spill_rhs_idx: &mut Vec<u32>,
        spill_rhs_val: &mut Vec<V>,
        pool_opt: Option<(&ThreadPool, usize)>,
    ) -> Option<()> {
        let k0 = sn.k0 as usize; let w = sn.width as usize; let r = sn.row_len as usize;
        let r_start = sn.row_start as usize; let u_start = sn.upd_start as usize;

        if w == 1 {
            let k = k0;
            let diag = (col_diag[k] - own_blk_lo) as usize;
            let inv = Self::factor_pivot::<INERTIA_MODE>(k, blocks[diag], scale, &mut orig_diag[k - own_col_lo], neg_acc, shift_acc)?;
            blocks[diag] = inv;
            let xk = mul_mv(&inv, rhs[k - own_col_lo]);
            rhs[k - own_col_lo] = xk;
            if r == 0 { return Some(()); }
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
            let hinv = unsafe { HoistedInv::from_inv(&inv) };
            for p in 0..r {
                let a = blocks[diag + 1 + p];
                let row = sn_rows[r_start + p] as usize;
                if SPILL && (row < own_col_lo || row >= own_col_hi) {
                    let mut dr = [0.0; 4]; sub_mv(&mut dr, &a, xk);
                    spill_rhs_idx.push(row as u32); spill_rhs_val.push(dr);
                } else {
                    sub_mv(&mut rhs[row - own_col_lo], &a, xk);
                }
                #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
                let l = unsafe { hinv.mul_left(&a) };
                #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
                let l = product(a, inv);
                scratch.l_buf[p] = l;
                scratch.at_dup[p] = AtDup::from_a(&a);
                blocks[diag + 1 + p] = l;
            }
            if r < 14 {
                let mut pos = u_start;
                for p in 0..r {
                    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
                    let hl = unsafe { HoistedL::from_l(&scratch.l_buf[p]) };
                    for q in 0..=p {
                        let dst_i = sn_upd[pos]; pos += 1;
                        if SPILL && (dst_i < own_blk_lo || dst_i >= own_blk_hi) {
                            let mut delta = ZERO;
                            #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
                            unsafe { hl.sub_into(&mut delta, &scratch.at_dup[q]); }
                            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma")))]
                            sub_mm_4x4_atdup(&mut delta, &scratch.l_buf[p], &scratch.at_dup[q]);
                            push_spill(dst_i, delta, spill_splits, spill_b_idx, spill_b_val);
                        } else {
                            #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
                            unsafe { hl.sub_into(&mut blocks[(dst_i - own_blk_lo) as usize], &scratch.at_dup[q]); }
                            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma")))]
                            sub_mm_4x4_atdup(&mut blocks[(dst_i - own_blk_lo) as usize], &scratch.l_buf[p], &scratch.at_dup[q]);
                        }
                    }
                }
            } else {
                let m_rows = 4 * r;
                let ld = (m_rows + 7) & !7;
                for p in 0..r {
                    let lp = &scratch.l_buf[p]; let atp = &scratch.at_dup[p]; let base = 4 * p;
                    for c in 0..4 {
                        let col_off = c * ld + base;
                        for rr in 0..4 {
                            scratch.l_cm[col_off + rr] = lp[rr][c];
                            scratch.a_cm[col_off + rr] = atp.rows[c][rr];
                        }
                    }
                }
                syrk_lower_rm(m_rows, 4, ld, &scratch.l_cm, &scratch.a_cm, &mut scratch.u_rm, ld, 0, m_rows);
                Self::scatter_u_rm::<SPILL>(
                    0, r, u_start, ld, sn_upd, &scratch.u_rm, blocks,
                    own_blk_lo, own_blk_hi, spill_splits, spill_b_idx, spill_b_val,
                );
            }
            return Some(());
        }

        // ====== SUPERNODE WIDTH >= 2 ======
        let use_syrk = r >= 6;
        let m_rows = 4 * r;
        let ld = (m_rows + 7) & !7;
        let kw = 4 * w;

        for j_sn in 0..w {
            let k = k0 + j_sn;
            let diag = (col_diag[k] - own_blk_lo) as usize;
            let inv = Self::factor_pivot::<INERTIA_MODE>(k, blocks[diag], scale, &mut orig_diag[k - own_col_lo], neg_acc, shift_acc)?;
            blocks[diag] = inv;
            let xk = mul_mv(&inv, rhs[k - own_col_lo]);
            rhs[k - own_col_lo] = xk;

            let rem_in = w - 1 - j_sn;
            let total_d = rem_in + r;
            if total_d == 0 { continue; }
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
            let hinv = unsafe { HoistedInv::from_inv(&inv) };
            for p in 0..rem_in {
                let a = blocks[diag + 1 + p];
                sub_mv(&mut rhs[k - own_col_lo + 1 + p], &a, xk);
                #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
                let l = unsafe { hinv.mul_left(&a) };
                #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
                let l = product(a, inv);
                scratch.l_buf[p] = l;
                scratch.at_dup[p] = AtDup::from_a(&a);
                blocks[diag + 1 + p] = l;
            }
            for p in 0..r {
                let a = blocks[diag + 1 + rem_in + p];
                let row = sn_rows[r_start + p] as usize;
                if SPILL && (row < own_col_lo || row >= own_col_hi) {
                    let mut dr = [0.0; 4]; sub_mv(&mut dr, &a, xk);
                    spill_rhs_idx.push(row as u32); spill_rhs_val.push(dr);
                } else {
                    sub_mv(&mut rhs[row - own_col_lo], &a, xk);
                }
                #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
                let l = unsafe { hinv.mul_left(&a) };
                #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
                let l = product(a, inv);
                scratch.l_buf[rem_in + p] = l;
                blocks[diag + 1 + rem_in + p] = l;
                if use_syrk {
                    let base_r = 4 * p;
                    for c in 0..4 {
                        let col_off = (4 * j_sn + c) * ld + base_r;
                        for rr in 0..4 {
                            scratch.l_cm[col_off + rr] = l[rr][c];
                            scratch.a_cm[col_off + rr] = a[rr][c];
                        }
                    }
                } else {
                    scratch.at_dup[rem_in + p] = AtDup::from_a(&a);
                }
            }
            // Internal supernode panel update: pre-pack l_buf into HoistedL ONCE per p
            // (eliminating 8x vinsertf64x4 per (q,p) pair!), and parallelize heavy trunk cols.
            if rem_in > 0 {
                #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
                {
                    for p in 0..total_d {
                        scratch.l_pack[p] = unsafe { HoistedL::from_l(&scratch.l_buf[p]) };
                    }
                    let did_par_pan = if !SPILL && rem_in >= 10 && total_d >= 32 {
                        if let Some((pool, max_t)) = pool_opt {
                            let nw = max_t.min(rem_in / 3);
                            if nw > 1 {
                                let blk_ptr = blocks.as_mut_ptr() as usize;
                                let at_dup = &scratch.at_dup[..rem_in];
                                let l_pack = &scratch.l_pack[..total_d];
                                pool.run(nw, |tid, n_w| {
                                    // Strided q gives balanced triangular load across strictly disjoint columns.
                                    let mut q = tid;
                                    while q < rem_in {
                                        let target_col = k + 1 + q;
                                        let t_diag = (col_diag[target_col] - own_blk_lo) as usize;
                                        let col_len = total_d - q;
                                        let col_sl = unsafe {
                                            slice::from_raw_parts_mut((blk_ptr as *mut M).add(t_diag), col_len)
                                        };
                                        unsafe {
                                            let hat = HoistedAt::from_at(&at_dup[q]);
                                            for off in 0..col_len {
                                                hat.sub_packed(&mut col_sl[off], &l_pack[q + off]);
                                            }
                                        }
                                        q += n_w;
                                    }
                                });
                                true
                            } else { false }
                        } else { false }
                    } else { false };
                    if !did_par_pan {
                        for q in 0..rem_in {
                            let target_col = k + 1 + q;
                            let t_diag = (col_diag[target_col] - own_blk_lo) as usize;
                            unsafe {
                                let hat = HoistedAt::from_at(&scratch.at_dup[q]);
                                hat.sub_packed(&mut blocks[t_diag], &scratch.l_pack[q]);
                                let mut dst_blk = t_diag + 1;
                                for p in (q + 1)..total_d {
                                    hat.sub_packed(&mut blocks[dst_blk], &scratch.l_pack[p]);
                                    dst_blk += 1;
                                }
                            }
                        }
                    }
                }
                #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma")))]
                {
                    let did_par_pan = if !SPILL && rem_in >= 10 && total_d >= 32 {
                        if let Some((pool, max_t)) = pool_opt {
                            let nw = max_t.min(rem_in / 3);
                            if nw > 1 {
                                let blk_ptr = blocks.as_mut_ptr() as usize;
                                let at_dup = &scratch.at_dup[..rem_in];
                                let l_buf = &scratch.l_buf[..total_d];
                                pool.run(nw, |tid, n_w| {
                                    let mut q = tid;
                                    while q < rem_in {
                                        let target_col = k + 1 + q;
                                        let t_diag = (col_diag[target_col] - own_blk_lo) as usize;
                                        let col_len = total_d - q;
                                        let col_sl = unsafe {
                                            slice::from_raw_parts_mut((blk_ptr as *mut M).add(t_diag), col_len)
                                        };
                                        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
                                        unsafe {
                                            let hat = HoistedAt256::from_at(&at_dup[q]);
                                            for off in 0..col_len {
                                                hat.sub_with_l(&mut col_sl[off], &l_buf[q + off]);
                                            }
                                        }
                                        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
                                        {
                                            let at_q = &at_dup[q];
                                            for off in 0..col_len {
                                                sub_mm_4x4_atdup(&mut col_sl[off], &l_buf[q + off], at_q);
                                            }
                                        }
                                        q += n_w;
                                    }
                                });
                                true
                            } else { false }
                        } else { false }
                    } else { false };
                    if !did_par_pan {
                        for q in 0..rem_in {
                            let target_col = k + 1 + q;
                            let t_diag = (col_diag[target_col] - own_blk_lo) as usize;
                            #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
                            unsafe {
                                let hat = HoistedAt256::from_at(&scratch.at_dup[q]);
                                hat.sub_with_l(&mut blocks[t_diag], &scratch.l_buf[q]);
                                let mut dst_blk = t_diag + 1;
                                for p in (q + 1)..total_d {
                                    hat.sub_with_l(&mut blocks[dst_blk], &scratch.l_buf[p]);
                                    dst_blk += 1;
                                }
                            }
                            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
                            {
                                let at_q = &scratch.at_dup[q];
                                sub_mm_4x4_atdup(&mut blocks[t_diag], &scratch.l_buf[q], at_q);
                                let mut dst_blk = t_diag + 1;
                                for p in (q + 1)..total_d {
                                    sub_mm_4x4_atdup(&mut blocks[dst_blk], &scratch.l_buf[p], at_q);
                                    dst_blk += 1;
                                }
                            }
                        }
                    }
                }
            }
            if !use_syrk && r > 0 {
                let mut pos = u_start;
                for p in 0..r {
                    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
                    let hl = unsafe { HoistedL::from_l(&scratch.l_buf[rem_in + p]) };
                    for q in 0..=p {
                        let dst_i = sn_upd[pos]; pos += 1;
                        if SPILL && (dst_i < own_blk_lo || dst_i >= own_blk_hi) {
                            let mut delta = ZERO;
                            #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
                            unsafe { hl.sub_into(&mut delta, &scratch.at_dup[rem_in + q]); }
                            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma")))]
                            sub_mm_4x4_atdup(&mut delta, &scratch.l_buf[rem_in + p], &scratch.at_dup[rem_in + q]);
                            push_spill(dst_i, delta, spill_splits, spill_b_idx, spill_b_val);
                        } else {
                            #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma"))]
                            unsafe { hl.sub_into(&mut blocks[(dst_i - own_blk_lo) as usize], &scratch.at_dup[rem_in + q]); }
                            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq", target_feature = "fma")))]
                            sub_mm_4x4_atdup(&mut blocks[(dst_i - own_blk_lo) as usize], &scratch.l_buf[rem_in + p], &scratch.at_dup[rem_in + q]);
                        }
                    }
                }
            }
        }

        if r == 0 || !use_syrk { return Some(()); }
        let u_ld = ld;
        // Fused parallel trunk SYRK + scatter_u_rm: each worker computes its L1-hot
        // triangular row strip [r0..r1) and immediately scatters into unique blocks!
        if !SPILL && r >= 28 && w >= 4 {
            if let Some((pool, max_t)) = pool_opt {
                let nw = max_t.min(r / 6);
                if nw > 1 {
                    let l_ptr = scratch.l_cm.as_ptr() as usize;
                    let a_ptr = scratch.a_cm.as_ptr() as usize;
                    let u_ptr = scratch.u_rm.as_mut_ptr() as usize;
                    let blk_ptr = blocks.as_mut_ptr() as usize;
                    assert!(scratch.u_rm.len() >= m_rows * u_ld);
                    let l_len = scratch.l_cm.len();
                    pool.run(nw, |tid, n_workers| {
                        let total_tri = (r * r) as f64;
                        let r0 = if tid == 0 { 0 } else { ((total_tri * (tid as f64) / (n_workers as f64)).sqrt() as usize & !1).min(r) };
                        let r1 = if tid + 1 == n_workers { r } else { ((total_tri * ((tid + 1) as f64) / (n_workers as f64)).sqrt() as usize & !1).min(r) };
                        if r0 < r1 {
                            let l_sl = unsafe { slice::from_raw_parts(l_ptr as *const f64, l_len) };
                            let a_sl = unsafe { slice::from_raw_parts(a_ptr as *const f64, l_len) };
                            let u_sl = unsafe {
                                slice::from_raw_parts_mut((u_ptr as *mut f64).add(4 * r0 * u_ld), 4 * (r1 - r0) * u_ld)
                            };
                            syrk_lower_rm(m_rows, kw, ld, l_sl, a_sl, u_sl, u_ld, 4 * r0, 4 * r1);
                            // Every (p, q) with q <= p maps to a strictly unique (row_p, col_q) block.
                            let mut pos = u_start + r0 * (r0 + 1) / 2;
                            for p in r0..r1 {
                                let pr0 = (4 * (p - r0)) * u_ld;
                                let pr1 = pr0 + u_ld; let pr2 = pr1 + u_ld; let pr3 = pr2 + u_ld;
                                for q in 0..=p {
                                    let jb = 4 * q;
                                    let dst_i = sn_upd[pos]; pos += 1;
                                    let dst = unsafe { &mut *(blk_ptr as *mut M).add((dst_i - own_blk_lo) as usize) };
                                    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
                                    unsafe {
                                        let dp = dst.as_mut_ptr() as *mut f64;
                                        let up = u_sl.as_ptr();
                                        _mm256_storeu_pd(dp,         _mm256_sub_pd(_mm256_loadu_pd(dp),         _mm256_loadu_pd(up.add(pr0 + jb))));
                                        _mm256_storeu_pd(dp.add(4),  _mm256_sub_pd(_mm256_loadu_pd(dp.add(4)),  _mm256_loadu_pd(up.add(pr1 + jb))));
                                        _mm256_storeu_pd(dp.add(8),  _mm256_sub_pd(_mm256_loadu_pd(dp.add(8)),  _mm256_loadu_pd(up.add(pr2 + jb))));
                                        _mm256_storeu_pd(dp.add(12), _mm256_sub_pd(_mm256_loadu_pd(dp.add(12)), _mm256_loadu_pd(up.add(pr3 + jb))));
                                    }
                                    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
                                    for c in 0..4 {
                                        dst[0][c] -= u_sl[pr0 + jb + c]; dst[1][c] -= u_sl[pr1 + jb + c];
                                        dst[2][c] -= u_sl[pr2 + jb + c]; dst[3][c] -= u_sl[pr3 + jb + c];
                                    }
                                }
                            }
                        }
                    });
                    return Some(());
                }
            }
        }
        syrk_lower_rm(m_rows, kw, ld, &scratch.l_cm, &scratch.a_cm, &mut scratch.u_rm, u_ld, 0, m_rows);
        Self::scatter_u_rm::<SPILL>(
            0, r, u_start, u_ld, sn_upd, &scratch.u_rm, blocks,
            own_blk_lo, own_blk_hi, spill_splits, spill_b_idx, spill_b_val,
        );
        Some(())
    }

    #[inline(always)]
    fn scatter_u_rm<const SPILL: bool>(
        p_start: usize, p_end: usize, u_start: usize, u_ld: usize, sn_upd: &[u32], u_rm: &[f64],
        blocks: &mut [M], own_blk_lo: u32, own_blk_hi: u32,
        spill_splits: &[u32], spill_b_idx: &mut [Vec<u32>], spill_b_val: &mut [Vec<M>],
    ) {
        let mut pos = u_start + p_start * (p_start + 1) / 2;
        for p in p_start..p_end {
            let r0 = (4 * (p - p_start)) * u_ld; let r1 = r0 + u_ld; let r2 = r1 + u_ld; let r3 = r2 + u_ld;
            for q in 0..=p {
                let jb = 4 * q;
                let dst_i = sn_upd[pos]; pos += 1;
                if SPILL && (dst_i < own_blk_lo || dst_i >= own_blk_hi) {
                    let mut delta = ZERO;
                    for c in 0..4 {
                        delta[0][c] = -u_rm[r0 + jb + c]; delta[1][c] = -u_rm[r1 + jb + c];
                        delta[2][c] = -u_rm[r2 + jb + c]; delta[3][c] = -u_rm[r3 + jb + c];
                    }
                    push_spill(dst_i, delta, spill_splits, spill_b_idx, spill_b_val);
                } else {
                    let dst = &mut blocks[(dst_i - own_blk_lo) as usize];
                    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
                    unsafe {
                        let dp = dst.as_mut_ptr() as *mut f64;
                        let up = u_rm.as_ptr();
                        _mm256_storeu_pd(dp,         _mm256_sub_pd(_mm256_loadu_pd(dp),         _mm256_loadu_pd(up.add(r0 + jb))));
                        _mm256_storeu_pd(dp.add(4),  _mm256_sub_pd(_mm256_loadu_pd(dp.add(4)),  _mm256_loadu_pd(up.add(r1 + jb))));
                        _mm256_storeu_pd(dp.add(8),  _mm256_sub_pd(_mm256_loadu_pd(dp.add(8)),  _mm256_loadu_pd(up.add(r2 + jb))));
                        _mm256_storeu_pd(dp.add(12), _mm256_sub_pd(_mm256_loadu_pd(dp.add(12)), _mm256_loadu_pd(up.add(r3 + jb))));
                    }
                    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
                    for c in 0..4 {
                        dst[0][c] -= u_rm[r0 + jb + c]; dst[1][c] -= u_rm[r1 + jb + c];
                        dst[2][c] -= u_rm[r2 + jb + c]; dst[3][c] -= u_rm[r3 + jb + c];
                    }
                }
            }
        }
    }

    /// Parallel backward substitution L^T x = y with optional fused post-scaling.
    fn backward_sub<const SCALED: bool>(&self, y: &mut [V]) {
        if self.use_par_bck {
            if let Some(pool) = get_pool(self.n_threads) {
                for &si in self.trunk_sns.iter().rev() {
                    let sn = &self.supernodes[si];
                    let k0 = sn.k0 as usize;
                    let k1 = k0 + sn.width as usize;
                    for k in (k0..k1).rev() {
                        let diag = self.col_diag[k] as usize;
                        let rs = self.col_row_ptr[k] as usize;
                        let re = self.col_row_ptr[k + 1] as usize;
                        let mut v = y[k];
                        for p in 0..(re - rs) {
                            let row = self.row_idx[rs + p] as usize;
                            sub_mtv(&mut v, &self.blocks[diag + 1 + p], y[row]);
                        }
                        y[k] = v;
                    }
                }
                let n_sub = self.subtrees.len();
                let next_task = AtomicUsize::new(0);
                let y_ptr = y.as_mut_ptr() as usize;
                let subtrees = &self.subtrees;
                let col_diag = &self.col_diag;
                let col_row_ptr = &self.col_row_ptr;
                let row_idx = &self.row_idx;
                let blocks = &self.blocks;
                let scale = &self.scale;
                pool.run(self.n_threads.min(n_sub), |_, _| {
                    loop {
                        let ti = next_task.fetch_add(1, Ordering::Relaxed);
                        if ti >= n_sub { break; }
                        let st = &subtrees[ti];
                        // This worker owns only the subtree. Rows outside it
                        // belong to the already solved, read-only (un-post-scaled) trunk.
                        let y_sl = unsafe {
                            slice::from_raw_parts_mut((y_ptr as *mut V).add(st.col_start), st.col_end - st.col_start)
                        };
                        for k in (st.col_start..st.col_end).rev() {
                            let diag = col_diag[k] as usize;
                            let rs = col_row_ptr[k] as usize;
                            let re = col_row_ptr[k + 1] as usize;
                            let mut v = y_sl[k - st.col_start];
                            for p in 0..(re - rs) {
                                let row = row_idx[rs + p] as usize;
                                let x = if (st.col_start..st.col_end).contains(&row) {
                                    y_sl[row - st.col_start]
                                } else {
                                    unsafe { *(y_ptr as *const V).add(row) }
                                };
                                sub_mtv(&mut v, &blocks[diag + 1 + p], x);
                            }
                            y_sl[k - st.col_start] = v;
                        }
                        if SCALED {
                            for k in st.col_start..st.col_end {
                                let sk = scale[k];
                                let yk = &mut y_sl[k - st.col_start];
                                for j in 0..4 { yk[j] *= sk[j]; }
                            }
                        }
                    }
                });
                if SCALED {
                    for &si in &self.trunk_sns {
                        let sn = &self.supernodes[si];
                        let k0 = sn.k0 as usize;
                        let k1 = k0 + sn.width as usize;
                        for k in k0..k1 {
                            for j in 0..4 { y[k][j] *= self.scale[k][j]; }
                        }
                    }
                }
                return;
            }
        }
        for k in (0..self.n).rev() {
            let diag = self.col_diag[k] as usize;
            let rs = self.col_row_ptr[k] as usize;
            let re = self.col_row_ptr[k + 1] as usize;
            let mut v = y[k];
            for p in 0..(re - rs) {
                let row = self.row_idx[rs + p] as usize;
                sub_mtv(&mut v, &self.blocks[diag + 1 + p], y[row]);
            }
            y[k] = v;
        }
        if SCALED {
            for k in 0..self.n {
                for j in 0..4 { y[k][j] *= self.scale[k][j]; }
            }
        }
    }

    fn factor_and_solve<const INERTIA_MODE: u8, const SCALED: bool>(&mut self) -> Option<()> {
        self.negative = 0;
        self.local_shifts = 0;
        let pool_opt = if self.use_par_factor { get_pool(self.n_threads) } else { None };
        if pool_opt.is_none() {
            let mut neg = 0usize; let mut shifts = 0usize;
            let (mut du2, mut dv) = (Vec::new(), Vec::new());
            for sn in &self.supernodes {
                Self::factor_supernode::<INERTIA_MODE, false>(
                    sn, &self.col_diag, &self.sn_rows, &self.sn_upd,
                    &mut self.blocks, &mut self.rhs, &self.scale, &mut self.orig_diag,
                    &mut self.scratch[0], &mut neg, &mut shifts,
                    0, u32::MAX, 0, usize::MAX,
                    &[], &mut [], &mut [], &mut du2, &mut dv, None,
                )?;
            }
            self.negative = neg; self.local_shifts = shifts;
        } else {
            let pool = pool_opt.unwrap();
            let n_sub = self.subtrees.len();
            let nb = self.n_spill_buckets;
            let max_w = self.n_threads.min(n_sub);
            let next_task = AtomicUsize::new(0);
            let failed = AtomicBool::new(false);
            let neg_total = AtomicUsize::new(0);
            let shift_total = AtomicUsize::new(0);

            let blocks_ptr = self.blocks.as_mut_ptr() as usize;
            let rhs_ptr = self.rhs.as_mut_ptr() as usize;
            let orig_diag_ptr = self.orig_diag.as_mut_ptr() as usize;
            let scratch_ptr = self.scratch.as_mut_ptr() as usize;
            let spill_b_idx_ptr = self.spill_b_idx.as_mut_ptr() as usize;
            let spill_b_val_ptr = self.spill_b_val.as_mut_ptr() as usize;
            let spill_ridx_ptr = self.spill_rhs_idx.as_mut_ptr() as usize;
            let spill_rval_ptr = self.spill_rhs_val.as_mut_ptr() as usize;

            let col_diag = &self.col_diag; let supernodes = &self.supernodes;
            let sn_rows = &self.sn_rows; let sn_upd = &self.sn_upd;
            let scale = &self.scale; let subtrees = &self.subtrees;
            let spill_splits = &self.spill_splits;

            pool.run(max_w, |tid, _| {
                let scr = unsafe { &mut *(scratch_ptr as *mut FactorScratch).add(tid) };
                let mut local_neg = 0usize; let mut local_sh = 0usize;
                loop {
                    if failed.load(Ordering::Relaxed) { break; }
                    let ti = next_task.fetch_add(1, Ordering::Relaxed);
                    if ti >= n_sub { break; }
                    let st = &subtrees[ti];
                    let blocks_sl = unsafe {
                        slice::from_raw_parts_mut((blocks_ptr as *mut M).add(st.blk_start as usize),
                                                  (st.blk_end - st.blk_start) as usize)
                    };
                    let rhs_sl = unsafe { slice::from_raw_parts_mut((rhs_ptr as *mut V).add(st.col_start), st.col_end - st.col_start) };
                    let od_sl = unsafe { slice::from_raw_parts_mut((orig_diag_ptr as *mut M).add(st.col_start), st.col_end - st.col_start) };
                    let sb_idx = unsafe { slice::from_raw_parts_mut((spill_b_idx_ptr as *mut Vec<u32>).add(ti * nb), nb) };
                    let sb_val = unsafe { slice::from_raw_parts_mut((spill_b_val_ptr as *mut Vec<M>).add(ti * nb), nb) };
                    for b in 0..nb { sb_idx[b].clear(); sb_val[b].clear(); }
                    let sr_idx = unsafe { &mut *(spill_ridx_ptr as *mut Vec<u32>).add(ti) };
                    let sr_val = unsafe { &mut *(spill_rval_ptr as *mut Vec<V>).add(ti) };
                    sr_idx.clear(); sr_val.clear();
                    for si in st.sn_start..st.sn_end {
                        let ok = Self::factor_supernode::<INERTIA_MODE, true>(
                            &supernodes[si], col_diag, sn_rows, sn_upd,
                            blocks_sl, rhs_sl, scale, od_sl, scr, &mut local_neg, &mut local_sh,
                            st.blk_start, st.blk_end, st.col_start, st.col_end,
                            spill_splits, sb_idx, sb_val, sr_idx, sr_val, None,
                        );
                        if ok.is_none() { failed.store(true, Ordering::Release); break; }
                    }
                }
                neg_total.fetch_add(local_neg, Ordering::Relaxed);
                shift_total.fetch_add(local_sh, Ordering::Relaxed);
            });

            if failed.load(Ordering::Acquire) { return None; }

            // Parallel AVX-512/AVX2 spillover merge in deterministic ascending sn_start order!
            // Each bucket b owns strictly disjoint trunk dst_i blocks via spill_splits.
            let merge_order = &self.subtree_merge_order;
            if nb > 1 {
                let spill_b_idx = &self.spill_b_idx;
                let spill_b_val = &self.spill_b_val;
                pool.run_chunks(nb, |b| {
                    for &ti in merge_order {
                        let s_idx = &spill_b_idx[ti * nb + b];
                        let s_val = &spill_b_val[ti * nb + b];
                        for p in 0..s_idx.len() {
                            let dst = unsafe { &mut *(blocks_ptr as *mut M).add(s_idx[p] as usize) };
                            add_block_4x4(dst, &s_val[p]);
                        }
                    }
                });
            } else {
                for &ti in merge_order {
                    let s_idx = &self.spill_b_idx[ti];
                    let s_val = &self.spill_b_val[ti];
                    for p in 0..s_idx.len() {
                        add_block_4x4(&mut self.blocks[s_idx[p] as usize], &s_val[p]);
                    }
                }
            }
            for &ti in merge_order {
                let sr_idx = &self.spill_rhs_idx[ti]; let sr_val = &self.spill_rhs_val[ti];
                for p in 0..sr_idx.len() {
                    let dst = &mut self.rhs[sr_idx[p] as usize];
                    let dv = &sr_val[p];
                    for r in 0..4 { dst[r] += dv[r]; }
                }
            }
            let mut trunk_neg = neg_total.load(Ordering::Relaxed);
            let mut trunk_sh = shift_total.load(Ordering::Relaxed);
            let (mut du2, mut dv) = (Vec::new(), Vec::new());
            let pool_arg = Some((pool, self.n_threads));
            for &si in &self.trunk_sns {
                Self::factor_supernode::<INERTIA_MODE, false>(
                    &self.supernodes[si], &self.col_diag, &self.sn_rows, &self.sn_upd,
                    &mut self.blocks, &mut self.rhs, &self.scale, &mut self.orig_diag,
                    &mut self.scratch[0], &mut trunk_neg, &mut trunk_sh,
                    0, u32::MAX, 0, usize::MAX,
                    &[], &mut [], &mut [], &mut du2, &mut dv, pool_arg,
                )?;
            }
            self.negative = trunk_neg; self.local_shifts = trunk_sh;
        }

        if INERTIA_MODE != 2 {
            let mut rhs = std::mem::take(&mut self.rhs);
            self.backward_sub::<SCALED>(&mut rhs);
            self.rhs = rhs;
        }
        Some(())
    }

    /// Parallel subtree-based forward/diag/backward triangular solve (`L D L^T x = y`)
    /// with optional fused pre/post diagonal scaling and deterministic sn_start spill merge!
    fn backsolve_impl<const SCALED: bool>(&mut self, y: &mut [V]) {
        let n = self.n;
        if self.use_par_bck {
            if let Some(pool) = get_pool(self.n_threads) {
                let n_sub = self.subtrees.len();
                let next_task = AtomicUsize::new(0);
                let y_ptr = y.as_mut_ptr() as usize;
                let sr_idx_ptr = self.spill_rhs_idx.as_mut_ptr() as usize;
                let sr_val_ptr = self.spill_rhs_val.as_mut_ptr() as usize;
                let subtrees = &self.subtrees;
                let col_diag = &self.col_diag;
                let col_row_ptr = &self.col_row_ptr;
                let row_idx = &self.row_idx;
                let blocks = &self.blocks;
                let scale = &self.scale;

                // 1. Parallel forward sweep on disjoint subtrees (+ fused pre-scaling & diag scale)
                pool.run(self.n_threads.min(n_sub), |_, _| {
                    loop {
                        let ti = next_task.fetch_add(1, Ordering::Relaxed);
                        if ti >= n_sub { break; }
                        let st = &subtrees[ti];
                        let sr_idx = unsafe { &mut *(sr_idx_ptr as *mut Vec<u32>).add(ti) };
                        let sr_val = unsafe { &mut *(sr_val_ptr as *mut Vec<V>).add(ti) };
                        sr_idx.clear(); sr_val.clear();
                        let y_sl = unsafe {
                            slice::from_raw_parts_mut((y_ptr as *mut V).add(st.col_start), st.col_end - st.col_start)
                        };
                        if SCALED {
                            for k in st.col_start..st.col_end {
                                let sk = scale[k];
                                let yk = &mut y_sl[k - st.col_start];
                                for j in 0..4 { yk[j] *= sk[j]; }
                            }
                        }
                        for k in st.col_start..st.col_end {
                            let yk = y_sl[k - st.col_start];
                            let diag = col_diag[k] as usize;
                            let rs = col_row_ptr[k] as usize;
                            let re = col_row_ptr[k + 1] as usize;
                            for p in 0..(re - rs) {
                                let row = row_idx[rs + p] as usize;
                                if row < st.col_start || row >= st.col_end {
                                    let mut dr = [0.0; 4];
                                    sub_mv(&mut dr, &blocks[diag + 1 + p], yk);
                                    sr_idx.push(row as u32); sr_val.push(dr);
                                } else {
                                    sub_mv(&mut y_sl[row - st.col_start], &blocks[diag + 1 + p], yk);
                                }
                            }
                            y_sl[k - st.col_start] = mul_mv(&blocks[diag], yk);
                        }
                    }
                });

                if SCALED {
                    for &si in &self.trunk_sns {
                        let sn = &self.supernodes[si];
                        let k0 = sn.k0 as usize;
                        let k1 = k0 + sn.width as usize;
                        for k in k0..k1 {
                            for j in 0..4 { y[k][j] *= self.scale[k][j]; }
                        }
                    }
                }
                // Merge spillover into trunk RHS in deterministic sn_start order
                for &ti in &self.subtree_merge_order {
                    let sr_idx = &self.spill_rhs_idx[ti];
                    let sr_val = &self.spill_rhs_val[ti];
                    for p in 0..sr_idx.len() {
                        let dst = &mut y[sr_idx[p] as usize];
                        let dv = &sr_val[p];
                        for r in 0..4 { dst[r] += dv[r]; }
                    }
                }
                // Trunk forward + diagonal
                for &si in &self.trunk_sns {
                    let sn = &self.supernodes[si];
                    let k0 = sn.k0 as usize;
                    let k1 = k0 + sn.width as usize;
                    for k in k0..k1 {
                        let yk = y[k];
                        let diag = self.col_diag[k] as usize;
                        let rs = self.col_row_ptr[k] as usize;
                        let re = self.col_row_ptr[k + 1] as usize;
                        for p in 0..(re - rs) {
                            let row = self.row_idx[rs + p] as usize;
                            sub_mv(&mut y[row], &self.blocks[diag + 1 + p], yk);
                        }
                        y[k] = mul_mv(&self.blocks[diag], yk);
                    }
                }
                // Parallel backward sweep (+ fused post-scaling)
                self.backward_sub::<SCALED>(y);
                return;
            }
        }
        // Single-threaded fused pre-scale + forward + diag + backward + post-scale
        if SCALED {
            for i in 0..n {
                for j in 0..4 { y[i][j] *= self.scale[i][j]; }
            }
        }
        for k in 0..n {
            let yk = y[k];
            let diag = self.col_diag[k] as usize;
            let rs = self.col_row_ptr[k] as usize;
            let re = self.col_row_ptr[k + 1] as usize;
            for p in 0..(re - rs) {
                let row = self.row_idx[rs + p] as usize;
                sub_mv(&mut y[row], &self.blocks[diag + 1 + p], yk);
            }
            y[k] = mul_mv(&self.blocks[diag], yk);
        }
        for k in (0..n).rev() {
            let diag = self.col_diag[k] as usize;
            let rs = self.col_row_ptr[k] as usize;
            let re = self.col_row_ptr[k + 1] as usize;
            let mut v = y[k];
            for p in 0..(re - rs) {
                let row = self.row_idx[rs + p] as usize;
                sub_mtv(&mut v, &self.blocks[diag + 1 + p], y[row]);
            }
            y[k] = v;
        }
        if SCALED {
            for i in 0..n {
                for j in 0..4 { y[i][j] *= self.scale[i][j]; }
            }
        }
    }

    #[inline]
    fn solve_with_factors(&mut self, y: &mut [V]) {
        if self.equilibrated {
            self.backsolve_impl::<true>(y);
        } else {
            self.backsolve_impl::<false>(y);
        }
    }

    fn refine_solution(&mut self, x: &mut [V], b_full: &[V], err: f64) -> f64 {
        let n = self.n;
        let mut work = std::mem::take(&mut self.work);
        let (mut best_r, bmax) = self.residual(x, b_full, &mut work);
        let thresh = (if err < 1e-4 { 1e-9 } else { 1e-7 }) * (1. + bmax);
        for _ in 0..2 {
            if best_r <= thresh || !best_r.is_finite() { break; }
            self.solve_with_factors(&mut work);
            for i in 0..n {
                for j in 0..4 { self.cand[i][j] = x[i][j] + work[i][j]; }
            }
            let (new_r, _) = self.residual(&self.cand, b_full, &mut work);
            if new_r < best_r {
                x.copy_from_slice(&self.cand);
                best_r = new_r;
            } else { break; }
        }
        self.work = work;
        best_r
    }

    fn residual(&self, x: &[V], b: &[V], out: &mut [V]) -> (f64, f64) {
        let n = self.n;
        if n >= 8000 && self.n_threads > 1 {
            if let Some(pool) = get_pool(self.n_threads) {
                let nw = self.n_threads.min(16);
                let mut partials = [(0.0f64, 0.0f64); 16];
                let p_ptr = partials.as_mut_ptr() as usize;
                let out_ptr = out.as_mut_ptr() as usize;
                let orig_diag = &self.orig_diag;
                let orig_off = &self.orig_off;
                let orig_u = &self.orig_u;
                let orig_v = &self.orig_v;
                let bo_ptr = &self.bus_orig_ptr;
                let bo_idx = &self.bus_orig_idx;
                pool.run(nw, |tid, n_w| {
                    let k0 = n * tid / n_w;
                    let k1 = n * (tid + 1) / n_w;
                    let out_sl = unsafe { slice::from_raw_parts_mut((out_ptr as *mut V).add(k0), k1 - k0) };
                    let mut rmax = 0.0f64;
                    let mut bmax = 0.0f64;
                    for off in 0..(k1 - k0) {
                        let k = k0 + off;
                        let mut v = b[k];
                        sub_mv(&mut v, &orig_diag[k], x[k]);
                        let s = bo_ptr[k] as usize;
                        let e = bo_ptr[k + 1] as usize;
                        for p in s..e {
                            let code = bo_idx[p];
                            let idx = (code >> 1) as usize;
                            if (code & 1) != 0 {
                                sub_mv(&mut v, &orig_off[idx], x[orig_u[idx] as usize]);
                            } else {
                                sub_mtv(&mut v, &orig_off[idx], x[orig_v[idx] as usize]);
                            }
                        }
                        out_sl[off] = v;
                        for j in 0..4 {
                            rmax = max_nan(rmax, v[j].abs());
                            bmax = max_nan(bmax, b[k][j].abs());
                        }
                    }
                    unsafe { *(p_ptr as *mut (f64, f64)).add(tid) = (rmax, bmax); }
                });
                let mut rmax = 0.0f64;
                let mut bmax = 0.0f64;
                for t in 0..nw {
                    rmax = max_nan(rmax, partials[t].0);
                    bmax = max_nan(bmax, partials[t].1);
                }
                return (rmax, bmax);
            }
        }
        for k in 0..n {
            let mut v = b[k];
            sub_mv(&mut v, &self.orig_diag[k], x[k]);
            out[k] = v;
        }
        for idx in 0..self.orig_u.len() {
            let u = self.orig_u[idx] as usize;
            let v = self.orig_v[idx] as usize;
            let a = &self.orig_off[idx];
            sub_mv(&mut out[v], a, x[u]);
            sub_mtv(&mut out[u], a, x[v]);
        }
        let mut rmax = 0.0_f64;
        let mut bmax = 0.0_f64;
        for i in 0..n {
            for j in 0..4 {
                rmax = max_nan(rmax, out[i][j].abs());
                bmax = max_nan(bmax, b[i][j].abs());
            }
        }
        (rmax, bmax)
    }

    fn scatter_to_blocks(&mut self, equilibrate: bool) {
        let n = self.n;
        let m_uniq = self.orig_u.len();
        let pool_opt = if self.n_threads > 1 { get_pool(self.n_threads) } else { None };
        if let Some(pool) = pool_opt {
            if self.blocks.len() >= 32_768 {
                let ptr = self.blocks.as_mut_ptr() as usize;
                let len = self.blocks.len();
                pool.run(self.n_threads, |tid, nw| {
                    let s = len * tid / nw; let e = len * (tid + 1) / nw;
                    let sl = unsafe { slice::from_raw_parts_mut((ptr as *mut M).add(s), e - s) };
                    sl.fill(ZERO);
                });
            } else {
                self.blocks.fill(ZERO);
            }
        } else {
            self.blocks.fill(ZERO);
        }

        if let Some(pool) = pool_opt {
            if n >= 8000 {
                let blk_ptr = self.blocks.as_mut_ptr() as usize;
                let col_diag = &self.col_diag; let orig_diag = &self.orig_diag;
                let orig_u = &self.orig_u; let orig_v = &self.orig_v;
                let orig_off = &self.orig_off; let orig_edge_blk = &self.orig_edge_blk;
                let scale = &self.scale;
                if !equilibrate {
                    pool.run(self.n_threads, |tid, nw| {
                        let ks = n * tid / nw; let ke = n * (tid + 1) / nw;
                        for k in ks..ke {
                            unsafe { *(blk_ptr as *mut M).add(col_diag[k] as usize) = orig_diag[k]; }
                        }
                        let es = m_uniq * tid / nw; let ee = m_uniq * (tid + 1) / nw;
                        for idx in es..ee {
                            unsafe { *(blk_ptr as *mut M).add(orig_edge_blk[idx] as usize) = orig_off[idx]; }
                        }
                    });
                } else {
                    pool.run(self.n_threads, |tid, nw| {
                        let ks = n * tid / nw; let ke = n * (tid + 1) / nw;
                        for k in ks..ke {
                            let dk = scale[k]; let d = &orig_diag[k];
                            let dst = unsafe { &mut *(blk_ptr as *mut M).add(col_diag[k] as usize) };
                            for r in 0..4 { let dkr = dk[r]; for s in 0..4 { dst[r][s] = d[r][s] * (dkr * dk[s]); } }
                        }
                        let es = m_uniq * tid / nw; let ee = m_uniq * (tid + 1) / nw;
                        for idx in es..ee {
                            let du = scale[orig_u[idx] as usize]; let dv = scale[orig_v[idx] as usize];
                            let a = &orig_off[idx];
                            let dst = unsafe { &mut *(blk_ptr as *mut M).add(orig_edge_blk[idx] as usize) };
                            for r in 0..4 { let dvr = dv[r]; for s in 0..4 { dst[r][s] = a[r][s] * (dvr * du[s]); } }
                        }
                    });
                }
                return;
            }
        }
        if !equilibrate {
            for k in 0..n { self.blocks[self.col_diag[k] as usize] = self.orig_diag[k]; }
            for idx in 0..m_uniq { self.blocks[self.orig_edge_blk[idx] as usize] = self.orig_off[idx]; }
        } else {
            for k in 0..n {
                let dk = self.scale[k]; let d = &self.orig_diag[k];
                let dst = &mut self.blocks[self.col_diag[k] as usize];
                for r in 0..4 { let dkr = dk[r]; for s in 0..4 { dst[r][s] = d[r][s] * (dkr * dk[s]); } }
            }
            for idx in 0..m_uniq {
                let du = self.scale[self.orig_u[idx] as usize]; let dv = self.scale[self.orig_v[idx] as usize];
                let a = &self.orig_off[idx];
                let dst = &mut self.blocks[self.orig_edge_blk[idx] as usize];
                for r in 0..4 { let dvr = dv[r]; for s in 0..4 { dst[r][s] = a[r][s] * (dvr * du[s]); } }
            }
        }
    }

    fn factor_and_solve_affine<const INERTIA_MODE: u8>(&mut self, check_res: bool) -> Option<()> {
        let n = self.n;
        let max_diag = if self.max_diag_val > 0.0 {
            self.max_diag_val
        } else {
            let mut md = 0.0_f64;
            for d in &self.orig_diag {
                md = md.max(d[0][0].abs()).max(d[1][1].abs()).max(d[2][2].abs()).max(d[3][3].abs());
            }
            self.max_diag_val = md;
            md
        };
        if INERTIA_MODE != 2 {
            self.rhs_orig.copy_from_slice(&self.rhs);
        }
        if max_diag <= 1e7 && !check_res {
            self.equilibrated = false;
            self.scale.fill([1.; 4]);
            self.scatter_to_blocks(false);
            self.factor_and_solve::<INERTIA_MODE, false>()?;
            return Some(());
        }

        self.equilibrated = true;
        // Parallel bus-gather equilibration: computes row max-norms, scale[k], and rhs[k] *= scale[k] in 1 pass!
        if n >= 8000 && self.n_threads > 1 {
            if let Some(pool) = get_pool(self.n_threads) {
                let orig_diag = &self.orig_diag;
                let orig_off = &self.orig_off;
                let bo_ptr = &self.bus_orig_ptr;
                let bo_idx = &self.bus_orig_idx;
                let scale_ptr = self.scale.as_mut_ptr() as usize;
                let rhs_ptr = self.rhs.as_mut_ptr() as usize;
                pool.run(self.n_threads, |tid, nw| {
                    let k0 = n * tid / nw;
                    let k1 = n * (tid + 1) / nw;
                    let sc_sl = unsafe { slice::from_raw_parts_mut((scale_ptr as *mut V).add(k0), k1 - k0) };
                    let rhs_sl = unsafe { slice::from_raw_parts_mut((rhs_ptr as *mut V).add(k0), k1 - k0) };
                    for off in 0..(k1 - k0) {
                        let k = k0 + off;
                        let d = &orig_diag[k];
                        let mut w = [
                            d[0][0].abs().max(d[0][1].abs()).max(d[0][2].abs()).max(d[0][3].abs()),
                            d[1][0].abs().max(d[1][1].abs()).max(d[1][2].abs()).max(d[1][3].abs()),
                            d[2][0].abs().max(d[2][1].abs()).max(d[2][2].abs()).max(d[2][3].abs()),
                            d[3][0].abs().max(d[3][1].abs()).max(d[3][2].abs()).max(d[3][3].abs()),
                        ];
                        let s = bo_ptr[k] as usize;
                        let e = bo_ptr[k + 1] as usize;
                        for p in s..e {
                            let code = bo_idx[p];
                            let a = &orig_off[(code >> 1) as usize];
                            if (code & 1) != 0 {
                                for r in 0..4 {
                                    let m = a[r][0].abs().max(a[r][1].abs()).max(a[r][2].abs()).max(a[r][3].abs());
                                    if m > w[r] { w[r] = m; }
                                }
                            } else {
                                for c in 0..4 {
                                    let m = a[0][c].abs().max(a[1][c].abs()).max(a[2][c].abs()).max(a[3][c].abs());
                                    if m > w[c] { w[c] = m; }
                                }
                            }
                        }
                        let mut sk = [1.0f64; 4];
                        for j in 0..4 {
                            if w[j] > 0. { sk[j] = w[j].sqrt().recip(); }
                            rhs_sl[off][j] *= sk[j];
                        }
                        sc_sl[off] = sk;
                    }
                });
                self.scatter_to_blocks(true);
                self.factor_and_solve::<INERTIA_MODE, true>()?;
                return Some(());
            }
        }
        for k in 0..n {
            let d = &self.orig_diag[k];
            let mut w = [0.0f64; 4];
            for r in 0..4 { w[r] = d[r][0].abs().max(d[r][1].abs()).max(d[r][2].abs()).max(d[r][3].abs()); }
            self.work[k] = w;
        }
        for idx in 0..self.orig_u.len() {
            let u = self.orig_u[idx] as usize; let v = self.orig_v[idx] as usize;
            let a = &self.orig_off[idx];
            for r in 0..4 {
                for s in 0..4 {
                    let val = a[r][s].abs();
                    if val > self.work[v][r] { self.work[v][r] = val; }
                    if val > self.work[u][s] { self.work[u][s] = val; }
                }
            }
        }
        for i in 0..n {
            for j in 0..4 {
                let v = self.work[i][j];
                let s = if v > 0. { v.sqrt().recip() } else { 1.0 };
                self.scale[i][j] = s;
                self.rhs[i][j] *= s;
            }
        }
        self.scatter_to_blocks(true);
        self.factor_and_solve::<INERTIA_MODE, true>()?;
        Some(())
    }
}

// ============================================================================
// Interior-Point Model (Fused Mehrotra PC + Smart Gondzio MCC)
// ============================================================================
#[derive(Default, Copy, Clone)]
struct Bound { base: f64, slope: f64 }
impl Bound {
    #[inline(always)]
    fn at(self, dx: f64) -> f64 { self.base + self.slope * dx }
}

#[inline(always)]
fn normal(x: f64, lo: f64, hi: f64, dual: f64) -> f64 {
    if !x.is_finite() || !dual.is_finite() {
        return f64::NAN;
    }
    if !lo.is_finite() && !hi.is_finite() {
        return dual.abs();
    }
    max_nan(
        (x - (x + dual).clamp(lo, hi)).abs(),
        dual.abs() * (x - x.clamp(lo, hi)).abs(),
    )
}

/// Gondzio lower-only complementarity delta with double-negative guard:
/// if both s_try <= 0 and z_try <= 0, their product would look positive, so negate it.
#[inline(always)]
fn mcc_dt(s_try: f64, z_try: f64, lo_box: f64, dtau_lim: f64) -> f64 {
    let v = if s_try <= 0.0 && z_try <= 0.0 {
        -(s_try * z_try)
    } else {
        s_try * z_try
    };
    if v < lo_box { (lo_box - v).min(dtau_lim) } else { 0.0 }
}

#[derive(Default, Copy, Clone)]
struct GeneratorStep { r: f64, inv: f64, bound: Bound }

#[derive(Default, Copy, Clone)]
struct ThermalStep { jac: [V; 2], denom: [f64; 2], c: [f64; 2], p: [f64; 3], inv_rho: f64 }

#[derive(Clone, Copy, Default)]
struct Interior { slack: f64, z: f64, margin: f64, ds: f64, dz: f64, prox: f64, inv_denom: f64 }
impl Interior {
    #[inline(always)]
    fn linearize(
        &mut self,
        margin: f64,
        z: f64,
        push: f64,
        target_init: f64,
        target_rhs: f64,
        prox: f64,
        min_rhs_z_mul: f64,
    ) -> Bound {
        if push > 0. {
            self.slack = margin.max(push);
            self.z = z.max(target_init / self.slack);
        }
        self.margin = margin;
        self.prox = prox;
        let inv_denom = (self.slack + prox * self.z).recip();
        self.inv_denom = inv_denom;
        let rhs_t = if min_rhs_z_mul > 0.0 && target_rhs > 0.0 {
            target_rhs.max(min_rhs_z_mul * self.z)
        } else {
            target_rhs
        };
        Bound { base: self.z + (rhs_t - self.z * margin) * inv_denom, slope: self.z * inv_denom }
    }
    #[inline(always)]
    fn eval_dir(&self, dx: f64, target: f64) -> (f64, f64) {
        let dz = (target - self.z * (self.margin - dx)) * self.inv_denom;
        let ds = self.margin - dx - self.slack + self.prox * dz;
        (ds, dz)
    }
    #[inline(always)]
    fn direction(&mut self, dx: f64, target: f64, frac: f64, step: &mut [f64; 2]) {
        let (ds, dz) = self.eval_dir(dx, target);
        self.ds = ds; self.dz = dz;
        if ds < 0. { step[0] = step[0].min(-frac * self.slack / ds); }
        if dz < 0. { step[1] = step[1].min(-frac * self.z / dz); }
    }
    #[inline(always)]
    fn advance_with(&mut self, ds: f64, dz: f64, step: [f64; 2]) -> f64 {
        self.slack += step[0] * ds;
        self.z += step[1] * dz;
        self.z
    }
    #[inline(always)]
    fn advance(&mut self, step: [f64; 2]) -> f64 {
        self.slack += step[0] * self.ds;
        self.z += step[1] * self.dz;
        self.z
    }
}

#[derive(Clone, Copy, Default)]
struct Pair { lo: Interior, hi: Interior }
impl Pair {
    #[inline(always)]
    fn linearize(&mut self, x: f64, lo: f64, hi: f64, dual: f64, push: f64, target_init: f64, target_rhs: f64) -> Bound {
        if !lo.is_finite() && !hi.is_finite() {
            self.lo = Interior::default();
            self.hi = Interior::default();
            return Bound { base: 0.0, slope: 0.0 };
        }
        let prox = 1e-6 / dual.abs().clamp(1., 1e5);
        if hi == lo {
            self.lo = Interior::default();
            self.hi = Interior::default();
            return Bound { base: dual + (x - lo) / prox, slope: prox.recip() };
        }
        let a = self.lo.linearize(x - lo, -dual, push, target_init, target_rhs, prox, 0.0);
        let b = self.hi.linearize(hi - x, dual, push, target_init, target_rhs, prox, 0.0);
        Bound { base: b.base - a.base, slope: b.slope + a.slope }
    }
    #[inline(always)]
    fn angle_eps(lo: f64, hi: f64) -> f64 { (1e-10_f64).min(1e-4 * (hi - lo)) }
    #[inline(always)]
    fn linearize_angle(&mut self, x: f64, lo: f64, hi: f64, dual: f64, push: f64, target_init: f64, target_rhs: f64) -> Bound {
        let prox = 1e-6 / dual.abs().clamp(1., 1e5);
        if hi == lo {
            self.lo = Interior::default();
            self.hi = Interior::default();
            return Bound { base: dual + (x - lo) / prox, slope: prox.recip() };
        }
        let eps = Self::angle_eps(lo, hi);
        let z_lo = if push > 0. { (-dual).max(0.) } else { self.lo.z };
        let z_hi = if push > 0. { dual.max(0.) } else { self.hi.z };
        let a = self.lo.linearize(x - lo, -dual, push, target_init.max(eps * z_lo), target_rhs, prox, eps);
        let b = self.hi.linearize(hi - x, dual, push, target_init.max(eps * z_hi), target_rhs, prox, eps);
        Bound { base: b.base - a.base, slope: b.slope + a.slope }
    }
}

const THERMAL_PROX: f64 = 1e-3;
const THERMAL_HESS_CAP: f64 = 3e10;
const THERMAL_COUPLE: f64 = 1. - 1e-7;

#[inline(always)]
fn thermal_prox(limit: f64, dual: f64) -> f64 { THERMAL_PROX.min(1e-4 * limit) / dual.max(1.) }

struct Path {
    boxes: Vec<[Pair; 2]>,
    generators: Vec<[Pair; 2]>,
    lines: Vec<[Interior; 2]>,
    push: f64,
    target: f64,
}

#[derive(Copy, Clone, Default)]
struct BranchBusOut {
    diag_a: [f64; 7],
    diag_b: [f64; 7],
    rhs_a: V,
    rhs_b: V,
    stat_a: [f64; 2],
    stat_b: [f64; 2],
    err: f64,
    angle_viol: f64,
}

pub struct Grid {
    angles: Vec<([f64; 3], Pair)>,
    plan: Plan,
    branch_perm: Vec<usize>,
    par_edge_splits: Vec<usize>,
    par_orig_splits: Vec<(usize, usize)>,
    bus_edge_ptr: Vec<u32>,
    bus_edge_idx: Vec<u32>,
    bus_gen_ptr: Vec<u32>,
    bus_gen_idx: Vec<u32>,
    ends: Vec<[usize; 2]>,
    buses: Vec<[f64; 6]>,
    lines: Vec<[f64; 9]>,
    line_has_rate: Vec<u8>,
    all_lines_rated: bool,
    gen: Vec<[f64; 7]>,
    gen_bus: Vec<u32>,
    thermal_sorted: Vec<[f64; 2]>,
    box_step: Vec<[Bound; 2]>,
    gen_step: Vec<[GeneratorStep; 2]>,
    thermal_step: Vec<ThermalStep>,
    stationarity: Vec<[f64; 2]>,
    branch_out: Vec<BranchBusOut>,
    branch_dr: Vec<[f64; 4]>,
    tau_box: Vec<[[f64; 2]; 2]>,
    tau_gen: Vec<[[f64; 2]; 2]>,
    tau_line: Vec<[f64; 2]>,
    tau_ang: Vec<[f64; 2]>,
    gen_db: Vec<[f64; 2]>,
    dx_cur: Vec<V>,
    rhs_cor: Vec<V>,
    rhs_total: Vec<V>,
    dx_try: Vec<V>,
    tau_box_try: Vec<[[f64; 2]; 2]>,
    tau_gen_try: Vec<[[f64; 2]; 2]>,
    tau_line_try: Vec<[f64; 2]>,
    tau_ang_try: Vec<[f64; 2]>,
    gen_db_try: Vec<[f64; 2]>,
    path: Path,
    poisoned: bool,
}

#[inline(always)]
fn compute_branch(
    flip: bool,
    va_a: f64, th_a: f64, lp_a: f64, lq_a: f64,
    va_b: f64, th_b: f64, lp_b: f64, lq_b: f64,
    sin: f64, cos: f64,
    line: &[f64; 9],
    mu_e: [f64; 2],
    has_angle: bool,
    angle_row: Option<&mut ([f64; 3], Pair)>,
    line_int: &mut [Interior; 2],
    push: f64,
    target_init: f64,
    target_rhs: f64,
    thermal_cap: f64,
    cross: &mut M,
) -> (BranchBusOut, ThermalStep) {
    let mut out = BranchBusOut::default();
    let mut err = 0.0f64;
    let mut angle_viol = 0.0f64;

    if has_angle {
        let ([lo, hi, mu], pair) = angle_row.unwrap();
        let delta = th_a - th_b;
        let h = pair.linearize_angle(delta, *lo, *hi, *mu, push, target_init, target_rhs);
        err = max_nan(err, normal(delta, *lo, *hi, *mu));
        angle_viol = max_nan(max_nan(angle_viol, *lo - delta), delta - *hi);
        out.stat_a[1] += *mu; out.stat_b[1] -= *mu;
        out.rhs_a[1] -= h.base; out.rhs_b[1] += h.base;
        out.diag_a[2] += h.slope; out.diag_b[2] += h.slope;
        cross[1][1] -= h.slope;
    }

    let limit = line[8];
    let vab = va_a * va_b;
    let va2 = va_a * va_a;
    let vb2 = va_b * va_b;

    let c0 = line[2] * cos + line[3] * sin;
    let d0 = line[2] * sin - line[3] * cos;
    let p0_val = line[0] * va2 + vab * c0;
    let q0_val = -line[1] * va2 + vab * d0;
    let p0_j = [2. * line[0] * va_a + va_b * c0, -vab * d0, va_a * c0, vab * d0];
    let q0_j = [-2. * line[1] * va_a + va_b * d0, vab * c0, va_a * d0, -vab * c0];

    let pow0 = p0_val * p0_val + q0_val * q0_val;
    let mu0 = mu_e[0];
    err = max_nan(err, normal(pow0, f64::NEG_INFINITY, limit, mu0));
    if pow0 > limit { err = max_nan(err, pow0.sqrt() - limit.sqrt()); }
    let jac0 = [
        2. * (p0_val * p0_j[0] + q0_val * q0_j[0]),
        2. * (p0_val * p0_j[1] + q0_val * q0_j[1]),
        2. * (p0_val * p0_j[2] + q0_val * q0_j[2]),
        2. * (p0_val * p0_j[3] + q0_val * q0_j[3]),
    ];

    let wp0 = -lp_a + 2. * mu0 * p0_val;
    let wq0 = -lq_a + 2. * mu0 * q0_val;
    let wc0 = wp0 * c0 + wq0 * d0;
    let wa0 = -wp0 * d0 + wq0 * c0;
    let mut h00 = 2. * (wp0 * line[0] - wq0 * line[1]);
    let mut h01 = va_b * wa0;
    let mut h02 = wc0;
    let mut h03 = -h01;
    let mut h11 = -vab * wc0;
    let mut h12 = va_a * wa0;
    let mut h13 = -h11;
    let mut h22 = 0.0;
    let mut h23 = -h12;
    let mut h33 = h11;

    if mu0 != 0. {
        let m2 = 2. * mu0;
        h00 += m2 * (p0_j[0] * p0_j[0] + q0_j[0] * q0_j[0]);
        h01 += m2 * (p0_j[0] * p0_j[1] + q0_j[0] * q0_j[1]);
        h02 += m2 * (p0_j[0] * p0_j[2] + q0_j[0] * q0_j[2]);
        h03 += m2 * (p0_j[0] * p0_j[3] + q0_j[0] * q0_j[3]);
        h11 += m2 * (p0_j[1] * p0_j[1] + q0_j[1] * q0_j[1]);
        h12 += m2 * (p0_j[1] * p0_j[2] + q0_j[1] * q0_j[2]);
        h13 += m2 * (p0_j[1] * p0_j[3] + q0_j[1] * q0_j[3]);
        h22 += m2 * (p0_j[2] * p0_j[2] + q0_j[2] * q0_j[2]);
        h23 += m2 * (p0_j[2] * p0_j[3] + q0_j[2] * q0_j[3]);
        h33 += m2 * (p0_j[3] * p0_j[3] + q0_j[3] * q0_j[3]);
    }

    let g0_0 = -lp_a * p0_j[0] - lq_a * q0_j[0];
    let g0_1 = -lp_a * p0_j[1] - lq_a * q0_j[1];
    let g0_2 = -lp_a * p0_j[2] - lq_a * q0_j[2];
    let g0_3 = -lp_a * p0_j[3] - lq_a * q0_j[3];
    out.stat_a[0] += g0_0 + mu0 * jac0[0]; out.stat_a[1] += g0_1 + mu0 * jac0[1];
    out.stat_b[0] += g0_2 + mu0 * jac0[2]; out.stat_b[1] += g0_3 + mu0 * jac0[3];
    out.rhs_a[0] -= g0_0; out.rhs_a[1] -= g0_1;
    out.rhs_b[0] -= g0_2; out.rhs_b[1] -= g0_3;
    out.rhs_a[2] += p0_val; out.rhs_a[3] += q0_val;

    let c1 = line[6] * cos - line[7] * sin;
    let d1 = -line[6] * sin - line[7] * cos;
    let p1_val = line[4] * vb2 + vab * c1;
    let q1_val = -line[5] * vb2 + vab * d1;
    let p1_ja = [va_b * c1, vab * d1, 2. * line[4] * va_b + va_a * c1, -vab * d1];
    let q1_ja = [va_b * d1, -vab * c1, -2. * line[5] * va_b + va_a * d1, vab * c1];

    let pow1 = p1_val * p1_val + q1_val * q1_val;
    let mu1 = mu_e[1];
    err = max_nan(err, normal(pow1, f64::NEG_INFINITY, limit, mu1));
    if pow1 > limit { err = max_nan(err, pow1.sqrt() - limit.sqrt()); }
    let jac1 = [
        2. * (p1_val * p1_ja[0] + q1_val * q1_ja[0]),
        2. * (p1_val * p1_ja[1] + q1_val * q1_ja[1]),
        2. * (p1_val * p1_ja[2] + q1_val * q1_ja[2]),
        2. * (p1_val * p1_ja[3] + q1_val * q1_ja[3]),
    ];

    let wp1 = -lp_b + 2. * mu1 * p1_val;
    let wq1 = -lq_b + 2. * mu1 * q1_val;
    let wc1 = wp1 * c1 + wq1 * d1;
    let wa1 = -wp1 * d1 + wq1 * c1;
    h22 += 2. * (wp1 * line[4] - wq1 * line[5]);
    h23 += va_a * wa1;
    h02 += wc1;
    h12 -= va_a * wa1;
    h33 -= vab * wc1;
    h03 += va_b * wa1;
    h13 += vab * wc1;
    h01 -= va_b * wa1;
    h11 -= vab * wc1;

    if mu1 != 0. {
        let m2 = 2. * mu1;
        h00 += m2 * (p1_ja[0] * p1_ja[0] + q1_ja[0] * q1_ja[0]);
        h01 += m2 * (p1_ja[0] * p1_ja[1] + q1_ja[0] * q1_ja[1]);
        h02 += m2 * (p1_ja[0] * p1_ja[2] + q1_ja[0] * q1_ja[2]);
        h03 += m2 * (p1_ja[0] * p1_ja[3] + q1_ja[0] * q1_ja[3]);
        h11 += m2 * (p1_ja[1] * p1_ja[1] + q1_ja[1] * q1_ja[1]);
        h12 += m2 * (p1_ja[1] * p1_ja[2] + q1_ja[1] * q1_ja[2]);
        h13 += m2 * (p1_ja[1] * p1_ja[3] + q1_ja[1] * q1_ja[3]);
        h22 += m2 * (p1_ja[2] * p1_ja[2] + q1_ja[2] * q1_ja[2]);
        h23 += m2 * (p1_ja[2] * p1_ja[3] + q1_ja[2] * q1_ja[3]);
        h33 += m2 * (p1_ja[3] * p1_ja[3] + q1_ja[3] * q1_ja[3]);
    }

    let g1_0 = -lp_b * p1_ja[0] - lq_b * q1_ja[0];
    let g1_1 = -lp_b * p1_ja[1] - lq_b * q1_ja[1];
    let g1_2 = -lp_b * p1_ja[2] - lq_b * q1_ja[2];
    let g1_3 = -lp_b * p1_ja[3] - lq_b * q1_ja[3];
    out.stat_a[0] += g1_0 + mu1 * jac1[0]; out.stat_a[1] += g1_1 + mu1 * jac1[1];
    out.stat_b[0] += g1_2 + mu1 * jac1[2]; out.stat_b[1] += g1_3 + mu1 * jac1[3];
    out.rhs_a[0] -= g1_0; out.rhs_a[1] -= g1_1;
    out.rhs_b[0] -= g1_2; out.rhs_b[1] -= g1_3;
    out.rhs_b[2] += p1_val; out.rhs_b[3] += q1_val;

    out.diag_a[3] = -p0_j[0]; out.diag_a[4] = -p0_j[1];
    out.diag_a[5] = -q0_j[0]; out.diag_a[6] = -q0_j[1];
    out.diag_b[3] = -p1_ja[2]; out.diag_b[4] = -p1_ja[3];
    out.diag_b[5] = -q1_ja[2]; out.diag_b[6] = -q1_ja[3];

    if !flip {
        cross[0][2] -= p0_j[2]; cross[0][3] -= q0_j[2];
        cross[1][2] -= p0_j[3]; cross[1][3] -= q0_j[3];
        cross[2][0] -= p1_ja[0]; cross[2][1] -= p1_ja[1];
        cross[3][0] -= q1_ja[0]; cross[3][1] -= q1_ja[1];
    } else {
        cross[0][2] -= p1_ja[0]; cross[0][3] -= q1_ja[0];
        cross[1][2] -= p1_ja[1]; cross[1][3] -= q1_ja[1];
        cross[2][0] -= p0_j[2]; cross[2][1] -= p0_j[3];
        cross[3][0] -= q0_j[2]; cross[3][1] -= q0_j[3];
    }

    let mut ts = ThermalStep::default();
    if limit.is_finite() {
        let mut m_vec = [0.; 2]; let mut z_vec = [0.; 2]; let mut s_vec = [0.; 2];
        let powers = [pow0, pow1];
        for side in 0..2 {
            let margin = limit - powers[side];
            let ls = &mut line_int[side];
            if push > 0. {
                ls.slack = margin.max(push);
                ls.z = mu_e[side].max(target_init / ls.slack);
            }
            ls.margin = margin;
            m_vec[side] = margin; z_vec[side] = ls.z; s_vec[side] = ls.slack;
        }
        let dual_scale = (mu0 + mu1).max(1.);
        let cap_inv = (thermal_cap * dual_scale).recip();
        let g00 = dot4(jac0, jac0); let g11 = dot4(jac1, jac1); let g01 = dot4(jac0, jac1);
        let e_line = thermal_prox(limit, dual_scale);
        let gprod = (g00 * g11).sqrt();
        let cos_j = if gprod > 0. { (g01 / gprod).clamp(-1., 1.) } else { 0. };
        let p00 = g00 * cap_inv + e_line;
        let p11 = g11 * cap_inv + e_line;
        let p01 = THERMAL_COUPLE * (g01 * cap_inv + cos_j * e_line);
        let d0_t = s_vec[0] + p00 * z_vec[0];
        let d1_t = s_vec[1] + p11 * z_vec[1];
        let c0_t = z_vec[0] / d0_t; let c1_t = z_vec[1] / d1_t;
        let inv_rho = (1. - c0_t * c1_t * p01 * p01).recip();
        ts = ThermalStep { jac: [jac0, jac1], denom: [d0_t, d1_t], c: [c0_t, c1_t], p: [p00, p11, p01], inv_rho };
        let q0_t = (target_rhs - z_vec[0] * m_vec[0]) / d0_t;
        let q1_t = (target_rhs - z_vec[1] * m_vec[1]) / d1_t;
        let base0 = z_vec[0] + (q0_t - c0_t * p01 * q1_t) * inv_rho;
        let base1 = z_vec[1] + (q1_t - c1_t * p01 * q0_t) * inv_rho;
        let w00 = c0_t * inv_rho; let w11 = c1_t * inv_rho; let w01 = -(c0_t * c1_t * p01) * inv_rho;

        out.rhs_a[0] -= base0 * jac0[0] + base1 * jac1[0];
        out.rhs_a[1] -= base0 * jac0[1] + base1 * jac1[1];
        out.rhs_b[0] -= base0 * jac0[2] + base1 * jac1[2];
        out.rhs_b[1] -= base0 * jac0[3] + base1 * jac1[3];

        let wj0_0 = w00 * jac0[0] + w01 * jac1[0]; let wj1_0 = w01 * jac0[0] + w11 * jac1[0];
        let wj0_1 = w00 * jac0[1] + w01 * jac1[1]; let wj1_1 = w01 * jac0[1] + w11 * jac1[1];
        let wj0_2 = w00 * jac0[2] + w01 * jac1[2]; let wj1_2 = w01 * jac0[2] + w11 * jac1[2];
        let wj0_3 = w00 * jac0[3] + w01 * jac1[3]; let wj1_3 = w01 * jac0[3] + w11 * jac1[3];

        h00 += wj0_0 * jac0[0] + wj1_0 * jac1[0]; h01 += wj0_0 * jac0[1] + wj1_0 * jac1[1];
        h02 += wj0_0 * jac0[2] + wj1_0 * jac1[2]; h03 += wj0_0 * jac0[3] + wj1_0 * jac1[3];
        h11 += wj0_1 * jac0[1] + wj1_1 * jac1[1]; h12 += wj0_1 * jac0[2] + wj1_1 * jac1[2];
        h13 += wj0_1 * jac0[3] + wj1_1 * jac1[3]; h22 += wj0_2 * jac0[2] + wj1_2 * jac1[2];
        h23 += wj0_2 * jac0[3] + wj1_2 * jac1[3]; h33 += wj0_3 * jac0[3] + wj1_3 * jac1[3];
    }

    out.diag_a[0] += h00; out.diag_a[1] += h01; out.diag_a[2] += h11;
    out.diag_b[0] += h22; out.diag_b[1] += h23; out.diag_b[2] += h33;
    if !flip {
        cross[0][0] += h02; cross[0][1] += h12; cross[1][0] += h03; cross[1][1] += h13;
    } else {
        cross[0][0] += h02; cross[0][1] += h03; cross[1][0] += h12; cross[1][1] += h13;
    }
    out.err = err; out.angle_viol = angle_viol;
    (out, ts)
}

impl Grid {
    fn assemble_affine(
        &mut self,
        bus: &[[f64; 6]],
        gen: &[V],
        load: &[[f64; 2]],
        reg: f64,
        thermal_cap: f64,
        target_rhs: f64,
    ) -> (f64, f64, f64) {
        let n = self.buses.len();
        let m = self.ends.len();
        let target_init = self.path.target;
        let has_angle = !self.angles.is_empty();
        let push = self.path.push;

        let par_pool = if m >= 10_000 && self.par_edge_splits.len() >= 3 {
            get_pool(self.plan.n_threads)
        } else {
            None
        };

        if let Some(pool) = par_pool {
            let ends = &self.ends; let lines = &self.lines;
            let thermal = &self.thermal_sorted;
            let bflip = &self.plan.branch_flip; let borig = &self.plan.branch_orig;
            let splits = &self.par_edge_splits; let orig_splits = &self.par_orig_splits;
            let n_chunks = splits.len() - 1;
            let angles_ptr = self.angles.as_mut_ptr() as usize;
            let line_int_ptr = self.path.lines.as_mut_ptr() as usize;
            let bout_ptr = self.branch_out.as_mut_ptr() as usize;
            let tstep_ptr = self.thermal_step.as_mut_ptr() as usize;
            let orig_off_ptr = self.plan.orig_off.as_mut_ptr() as usize;

            // Pass 1: Parallel branch evaluation + fused parallel orig_off zeroing.
            pool.run_chunks(n_chunks, |tid| {
                let (os, oe) = orig_splits[tid];
                if os < oe {
                    let oo_sl = unsafe { slice::from_raw_parts_mut((orig_off_ptr as *mut M).add(os), oe - os) };
                    oo_sl.fill(ZERO);
                }
                let s = splits[tid]; let e_end = splits[tid + 1];
                let mut e = s;
                while e < e_end {
                    let chunk = (e_end - e).min(8);
                    let mut dx = [0.0f64; 8];
                    for j in 0..chunk { let [a, b] = ends[e + j]; dx[j] = bus[a][1] - bus[b][1]; }
                    let (sv, cv) = sincos_batch8(dx);
                    for j in 0..chunk {
                        let idx = e + j;
                        let [a, b] = ends[idx];
                        let ba = bus[a]; let bb = bus[b];
                        let a_opt = if has_angle { Some(unsafe { &mut *(angles_ptr as *mut ([f64; 3], Pair)).add(idx) }) } else { None };
                        let lint = unsafe { &mut *(line_int_ptr as *mut [Interior; 2]).add(idx) };
                        let cross = unsafe { &mut *(orig_off_ptr as *mut M).add(borig[idx] as usize) };
                        let (bo, ts) = compute_branch(
                            bflip[idx] != 0,
                            ba[0], ba[1], ba[2], ba[3], bb[0], bb[1], bb[2], bb[3],
                            sv[j], cv[j], &lines[idx], thermal[idx], has_angle, a_opt, lint,
                            push, target_init, target_rhs, thermal_cap, cross,
                        );
                        unsafe {
                            *(bout_ptr as *mut BranchBusOut).add(idx) = bo;
                            *(tstep_ptr as *mut ThermalStep).add(idx) = ts;
                        }
                    }
                    e += chunk;
                }
            });

            // Pass 2: Parallel bus-gather fusing bus init + branch reduction + gen elimination!
            let nw = self.plan.n_threads.min(16);
            let mut partials = [(0.0f64, 0.0f64, 0.0f64, 0.0f64); 16];
            let p_ptr = partials.as_mut_ptr() as usize;
            let buses_spec = &self.buses;
            let gen_spec = &self.gen;
            let be_ptr = &self.bus_edge_ptr;
            let be_idx = &self.bus_edge_idx;
            let bg_ptr = &self.bus_gen_ptr;
            let bg_idx = &self.bus_gen_idx;
            let branch_out = &self.branch_out;

            let boxes_ptr = self.path.boxes.as_mut_ptr() as usize;
            let box_step_ptr = self.box_step.as_mut_ptr() as usize;
            let orig_diag_ptr = self.plan.orig_diag.as_mut_ptr() as usize;
            let rhs_ptr = self.plan.rhs.as_mut_ptr() as usize;
            let stat_ptr = self.stationarity.as_mut_ptr() as usize;
            let gens_p_ptr = self.path.generators.as_mut_ptr() as usize;
            let gen_step_ptr = self.gen_step.as_mut_ptr() as usize;

            pool.run(nw, |tid, n_w| {
                let i0 = n * tid / n_w;
                let i1 = n * (tid + 1) / n_w;
                let boxes_sl = unsafe { slice::from_raw_parts_mut((boxes_ptr as *mut [Pair; 2]).add(i0), i1 - i0) };
                let bstep_sl = unsafe { slice::from_raw_parts_mut((box_step_ptr as *mut [Bound; 2]).add(i0), i1 - i0) };
                let od_sl = unsafe { slice::from_raw_parts_mut((orig_diag_ptr as *mut M).add(i0), i1 - i0) };
                let rhs_sl = unsafe { slice::from_raw_parts_mut((rhs_ptr as *mut V).add(i0), i1 - i0) };
                let stat_sl = unsafe { slice::from_raw_parts_mut((stat_ptr as *mut [f64; 2]).add(i0), i1 - i0) };
                let mut err_l = 0.0f64;
                let mut angv_l = 0.0f64;
                let mut md_l = 0.0f64;
                let mut res_l = 0.0f64;

                for off in 0..(i1 - i0) {
                    let i = i0 + off;
                    let [v, theta, lp, lq, mv, mt] = bus[i];
                    let [gs, bs, vmin, vmax, amin, amax] = buses_spec[i];
                    let bv = boxes_sl[off][0].linearize(v, vmin, vmax, mv, push, target_init, target_rhs);
                    let ba = boxes_sl[off][1].linearize(theta, amin, amax, mt, push, target_init, target_rhs);
                    bstep_sl[off] = [bv, ba];
                    let dv = 2. * (bs * lq - gs * lp);
                    let mut diag = ZERO;
                    diag[0][0] = reg + bv.slope + dv; diag[1][1] = reg + ba.slope;
                    diag[2][2] = -1e-11; diag[3][3] = -1e-11;
                    diag[0][2] = -2. * gs * v; diag[2][0] = diag[0][2];
                    diag[0][3] = 2. * bs * v;  diag[3][0] = diag[0][3];
                    let mut r_i = [-dv * v - bv.base, -ba.base, load[i][0] + gs * v * v, load[i][1] - bs * v * v];
                    let mut st_i = [dv * v + mv, mt];
                    err_l = max_nan(err_l, max_nan(normal(v, vmin, vmax, mv), normal(theta, amin, amax, mt)));

                    let es = be_ptr[i] as usize;
                    let ee = be_ptr[i + 1] as usize;
                    for p in es..ee {
                        let code = be_idx[p];
                        let e = (code >> 1) as usize;
                        let bo = &branch_out[e];
                        if (code & 1) == 0 {
                            err_l = max_nan(err_l, bo.err);
                            angv_l = max_nan(angv_l, bo.angle_viol);
                            st_i[0] += bo.stat_a[0]; st_i[1] += bo.stat_a[1];
                            for u in 0..4 { r_i[u] += bo.rhs_a[u]; }
                            diag[0][0] += bo.diag_a[0]; diag[0][1] += bo.diag_a[1]; diag[1][0] += bo.diag_a[1]; diag[1][1] += bo.diag_a[2];
                            diag[0][2] += bo.diag_a[3]; diag[2][0] += bo.diag_a[3]; diag[1][2] += bo.diag_a[4]; diag[2][1] += bo.diag_a[4];
                            diag[0][3] += bo.diag_a[5]; diag[3][0] += bo.diag_a[5]; diag[1][3] += bo.diag_a[6]; diag[3][1] += bo.diag_a[6];
                        } else {
                            st_i[0] += bo.stat_b[0]; st_i[1] += bo.stat_b[1];
                            for u in 0..4 { r_i[u] += bo.rhs_b[u]; }
                            diag[0][0] += bo.diag_b[0]; diag[0][1] += bo.diag_b[1]; diag[1][0] += bo.diag_b[1]; diag[1][1] += bo.diag_b[2];
                            diag[0][2] += bo.diag_b[3]; diag[2][0] += bo.diag_b[3]; diag[1][2] += bo.diag_b[4]; diag[2][1] += bo.diag_b[4];
                            diag[0][3] += bo.diag_b[5]; diag[3][0] += bo.diag_b[5]; diag[1][3] += bo.diag_b[6]; diag[3][1] += bo.diag_b[6];
                        }
                    }
                    let st_max = max_nan(st_i[0].abs(), st_i[1].abs());
                    err_l = max_nan(err_l, st_max);
                    res_l = max_nan(res_l, st_max);
                    r_i[2] = -r_i[2]; r_i[3] = -r_i[3];

                    let gs_p = bg_ptr[i] as usize;
                    let ge_p = bg_ptr[i + 1] as usize;
                    let mut sum_r0 = 0.0f64;
                    let mut sum_r1 = 0.0f64;
                    for p in gs_p..ge_p {
                        let g = bg_idx[p] as usize;
                        let spec = gen_spec[g];
                        let xg = gen[g];
                        // Each generator belongs uniquely to bus i -> strictly disjoint!
                        let gpair = unsafe { &mut *(gens_p_ptr as *mut [Pair; 2]).add(g) };
                        let gstep = unsafe { &mut *(gen_step_ptr as *mut [GeneratorStep; 2]).add(g) };
                        for u in 0..2 {
                            let lo = spec[1 + 2 * u]; let hi = spec[2 + 2 * u];
                            let bound = gpair[u].linearize(xg[u], lo, hi, xg[u + 2], push, target_init, target_rhs);
                            let (c2, c1) = if u == 0 { (2. * spec[5], spec[6]) } else { (0., 0.) };
                            let grad = c2 * xg[u] + c1 + bus[i][2 + u];
                            let gstat = (grad + xg[u + 2]).abs();
                            err_l = max_nan(err_l, max_nan(normal(xg[u], lo, hi, xg[u + 2]), gstat));
                            res_l = max_nan(res_l, gstat);
                            let inv = (c2 + reg + bound.slope).recip();
                            let r = -(grad + bound.base) * inv;
                            gstep[u] = GeneratorStep { r, inv, bound };
                            r_i[u + 2] += xg[u];
                            diag[u + 2][u + 2] -= inv;
                            if u == 0 { sum_r0 += r; } else { sum_r1 += r; }
                        }
                    }
                    let pb_max = max_nan(r_i[2].abs(), r_i[3].abs());
                    err_l = max_nan(err_l, pb_max);
                    res_l = max_nan(res_l, pb_max);
                    r_i[2] = -r_i[2] - sum_r0;
                    r_i[3] = -r_i[3] - sum_r1;
                    od_sl[off] = diag;
                    md_l = md_l
                        .max(diag[0][0].abs())
                        .max(diag[1][1].abs())
                        .max(diag[2][2].abs())
                        .max(diag[3][3].abs());
                    rhs_sl[off] = r_i;
                    stat_sl[off] = st_i;
                }
                unsafe { *(p_ptr as *mut (f64, f64, f64, f64)).add(tid) = (err_l, angv_l, md_l, res_l); }
            });

            let mut err = 0.0f64;
            let mut angle_viol = 0.0f64;
            let mut max_diag = 0.0f64;
            let mut eq_stat_res = 0.0f64;
            for t in 0..nw {
                err = max_nan(err, partials[t].0);
                angle_viol = max_nan(angle_viol, partials[t].1);
                max_diag = max_diag.max(partials[t].2);
                eq_stat_res = max_nan(eq_stat_res, partials[t].3);
            }
            self.plan.max_diag_val = max_diag;
            return (err, angle_viol, eq_stat_res);
        }

        // Sequential path for small grids or single-threaded execution
        self.plan.max_diag_val = 0.0;
        self.plan.orig_off.fill(ZERO);
        let mut err = 0.0_f64;
        let mut angle_viol = 0.0_f64;
        let mut eq_stat_res = 0.0_f64;

        for i in 0..n {
            let [v, theta, lp, lq, mv, mt] = bus[i];
            let [gs, bs, vmin, vmax, amin, amax] = self.buses[i];
            let bv = self.path.boxes[i][0].linearize(v, vmin, vmax, mv, push, target_init, target_rhs);
            let ba = self.path.boxes[i][1].linearize(theta, amin, amax, mt, push, target_init, target_rhs);
            self.box_step[i] = [bv, ba];
            let dv = 2. * (bs * lq - gs * lp);
            let mut diag = ZERO;
            diag[0][0] = reg + bv.slope + dv; diag[1][1] = reg + ba.slope;
            diag[2][2] = -1e-11; diag[3][3] = -1e-11;
            diag[0][2] = -2. * gs * v; diag[2][0] = diag[0][2];
            diag[0][3] = 2. * bs * v;  diag[3][0] = diag[0][3];
            self.plan.orig_diag[i] = diag;
            self.plan.rhs[i] = [-dv * v - bv.base, -ba.base, load[i][0] + gs * v * v, load[i][1] - bs * v * v];
            self.stationarity[i] = [dv * v + mv, mt];
            err = max_nan(err, max_nan(normal(v, vmin, vmax, mv), normal(theta, amin, amax, mt)));
        }

        self.assemble_branches_seq(bus, target_init, target_rhs, thermal_cap, &mut err, &mut angle_viol);

        let plan = &mut self.plan;
        for (i, stat) in self.stationarity.iter().enumerate() {
            let st_max = max_nan(stat[0].abs(), stat[1].abs());
            err = max_nan(err, st_max);
            eq_stat_res = max_nan(eq_stat_res, st_max);
            plan.rhs[i][2] = -plan.rhs[i][2]; plan.rhs[i][3] = -plan.rhs[i][3];
        }
        for (g, x) in gen.iter().enumerate() {
            let spec = self.gen[g];
            let i = spec[0] as usize;
            for u in 0..2 {
                let lo = spec[1 + 2 * u]; let hi = spec[2 + 2 * u];
                let bound = self.path.generators[g][u].linearize(x[u], lo, hi, x[u + 2], push, target_init, target_rhs);
                let (c2, c1) = if u == 0 { (2. * spec[5], spec[6]) } else { (0., 0.) };
                let grad = c2 * x[u] + c1 + bus[i][2 + u];
                let gstat = (grad + x[u + 2]).abs();
                err = max_nan(err, max_nan(normal(x[u], lo, hi, x[u + 2]), gstat));
                eq_stat_res = max_nan(eq_stat_res, gstat);
                let inv = (c2 + reg + bound.slope).recip();
                let r = -(grad + bound.base) * inv;
                self.gen_step[g][u] = GeneratorStep { r, inv, bound };
                plan.rhs[i][u + 2] += x[u];
                plan.orig_diag[i][u + 2][u + 2] -= inv;
            }
        }
        for row in &mut plan.rhs {
            let pb_max = max_nan(row[2].abs(), row[3].abs());
            err = max_nan(err, pb_max);
            eq_stat_res = max_nan(eq_stat_res, pb_max);
            row[2] = -row[2]; row[3] = -row[3];
        }
        for (g, step) in self.gen_step.iter().enumerate() {
            let i = self.gen[g][0] as usize;
            for u in 0..2 { plan.rhs[i][u + 2] -= step[u].r; }
        }
        (err, angle_viol, eq_stat_res)
    }

    fn assemble_branches_seq(
        &mut self, bus: &[[f64; 6]], target_init: f64, target_rhs: f64, thermal_cap: f64,
        err: &mut f64, angle_viol: &mut f64,
    ) {
        let m = self.ends.len();
        let has_angle = !self.angles.is_empty();
        let push = self.path.push;
        let mut e = 0usize;
        while e < m {
            let chunk = (m - e).min(8);
            let mut dx = [0.0f64; 8];
            for j in 0..chunk { let [a, b] = self.ends[e + j]; dx[j] = bus[a][1] - bus[b][1]; }
            let (sv, cv) = sincos_batch8(dx);
            for j in 0..chunk {
                let idx = e + j;
                let [a, b] = self.ends[idx];
                let ba = bus[a]; let bb = bus[b];
                let a_opt = if has_angle { Some(&mut self.angles[idx]) } else { None };
                let oe = self.plan.branch_orig[idx] as usize;
                let (bo, ts) = compute_branch(
                    self.plan.branch_flip[idx] != 0,
                    ba[0], ba[1], ba[2], ba[3], bb[0], bb[1], bb[2], bb[3],
                    sv[j], cv[j], &self.lines[idx], self.thermal_sorted[idx], has_angle, a_opt,
                    &mut self.path.lines[idx], push, target_init, target_rhs, thermal_cap,
                    &mut self.plan.orig_off[oe],
                );
                self.thermal_step[idx] = ts;
                *err = max_nan(*err, bo.err); *angle_viol = max_nan(*angle_viol, bo.angle_viol);
                self.stationarity[a][0] += bo.stat_a[0]; self.stationarity[a][1] += bo.stat_a[1];
                self.stationarity[b][0] += bo.stat_b[0]; self.stationarity[b][1] += bo.stat_b[1];
                let plan = &mut self.plan;
                for u in 0..4 { plan.rhs[a][u] += bo.rhs_a[u]; plan.rhs[b][u] += bo.rhs_b[u]; }
                let da = &mut plan.orig_diag[a];
                da[0][0] += bo.diag_a[0]; da[0][1] += bo.diag_a[1]; da[1][0] += bo.diag_a[1]; da[1][1] += bo.diag_a[2];
                da[0][2] += bo.diag_a[3]; da[2][0] += bo.diag_a[3]; da[1][2] += bo.diag_a[4]; da[2][1] += bo.diag_a[4];
                da[0][3] += bo.diag_a[5]; da[3][0] += bo.diag_a[5]; da[1][3] += bo.diag_a[6]; da[3][1] += bo.diag_a[6];
                let db = &mut plan.orig_diag[b];
                db[0][0] += bo.diag_b[0]; db[0][1] += bo.diag_b[1]; db[1][0] += bo.diag_b[1]; db[1][1] += bo.diag_b[2];
                db[0][2] += bo.diag_b[3]; db[2][0] += bo.diag_b[3]; db[1][2] += bo.diag_b[4]; db[2][1] += bo.diag_b[4];
                db[0][3] += bo.diag_b[5]; db[3][0] += bo.diag_b[5]; db[1][3] += bo.diag_b[6]; db[3][1] += bo.diag_b[6];
            }
            e += chunk;
        }
    }

    fn eval_directions_const_tau(&mut self, dx: &[V], tau_base: f64, frac: f64) -> [f64; 2] {
        let n = self.buses.len();
        let ng = self.gen.len();
        let m = self.ends.len();
        let na = self.angles.len();
        let nw_cfg = self.plan.n_threads;

        if m >= 12_000 && nw_cfg > 1 {
            if let Some(pool) = get_pool(nw_cfg) {
                let nw = nw_cfg.min(16);
                let mut partials = [[1.0f64; 2]; 16];
                let p_ptr = partials.as_mut_ptr() as usize;
                let boxes_ptr = self.path.boxes.as_mut_ptr() as usize;
                let gens_ptr = self.path.generators.as_mut_ptr() as usize;
                let lines_p_ptr = self.path.lines.as_mut_ptr() as usize;
                let ang_ptr = self.angles.as_mut_ptr() as usize;
                let gen_bus = &self.gen_bus;
                let gen_step = &self.gen_step;
                let has_rate = &self.line_has_rate;
                let all_rated = self.all_lines_rated;
                let ends = &self.ends;
                let thermal_step = &self.thermal_step;
                pool.run(nw, |tid, n_w| {
                    let mut st = [1.0f64, 1.0f64];
                    let i0 = n * tid / n_w; let i1 = n * (tid + 1) / n_w;
                    let boxes_sl = unsafe { slice::from_raw_parts_mut((boxes_ptr as *mut [Pair; 2]).add(i0), i1 - i0) };
                    for (off, pairs) in boxes_sl.iter_mut().enumerate() {
                        let i = i0 + off;
                        for j in 0..2 {
                            if pairs[j].hi.slack > 0. {
                                let d = dx[i][j];
                                pairs[j].lo.direction(-d, tau_base, frac, &mut st);
                                pairs[j].hi.direction(d, tau_base, frac, &mut st);
                            }
                        }
                    }
                    let g0 = ng * tid / n_w; let g1 = ng * (tid + 1) / n_w;
                    let gens_sl = unsafe { slice::from_raw_parts_mut((gens_ptr as *mut [Pair; 2]).add(g0), g1 - g0) };
                    for (off, pairs) in gens_sl.iter_mut().enumerate() {
                        let g = g0 + off;
                        let i = gen_bus[g] as usize;
                        for j in 0..2 {
                            if pairs[j].hi.slack > 0. {
                                let s = gen_step[g][j];
                                let d = s.r - s.inv * dx[i][j + 2];
                                pairs[j].lo.direction(-d, tau_base, frac, &mut st);
                                pairs[j].hi.direction(d, tau_base, frac, &mut st);
                            }
                        }
                    }
                    let e0 = m * tid / n_w; let e1 = m * (tid + 1) / n_w;
                    let lp_sl = unsafe { slice::from_raw_parts_mut((lines_p_ptr as *mut [Interior; 2]).add(e0), e1 - e0) };
                    for (off, pair) in lp_sl.iter_mut().enumerate() {
                        let e = e0 + off;
                        if !all_rated && has_rate[e] == 0 { continue; }
                        let [a, b] = ends[e];
                        let dx_ab = [dx[a][0], dx[a][1], dx[b][0], dx[b][1]];
                        let ts = thermal_step[e];
                        let jdx0 = dot4(ts.jac[0], dx_ab);
                        let jdx1 = dot4(ts.jac[1], dx_ab);
                        let q0 = (tau_base - pair[0].z * (pair[0].margin - jdx0)) / ts.denom[0];
                        let q1 = (tau_base - pair[1].z * (pair[1].margin - jdx1)) / ts.denom[1];
                        let dz0 = (q0 - ts.c[0] * ts.p[2] * q1) * ts.inv_rho;
                        let dz1 = (q1 - ts.c[1] * ts.p[2] * q0) * ts.inv_rho;
                        pair[0].ds = pair[0].margin - jdx0 - pair[0].slack + ts.p[0] * dz0 + ts.p[2] * dz1;
                        pair[1].ds = pair[1].margin - jdx1 - pair[1].slack + ts.p[2] * dz0 + ts.p[1] * dz1;
                        pair[0].dz = dz0; pair[1].dz = dz1;
                        if pair[0].ds < 0. { st[0] = st[0].min(-frac * pair[0].slack / pair[0].ds); }
                        if pair[0].dz < 0. { st[1] = st[1].min(-frac * pair[0].z / pair[0].dz); }
                        if pair[1].ds < 0. { st[0] = st[0].min(-frac * pair[1].slack / pair[1].ds); }
                        if pair[1].dz < 0. { st[1] = st[1].min(-frac * pair[1].z / pair[1].dz); }
                    }
                    if na > 0 {
                        let a0 = na * tid / n_w; let a1 = na * (tid + 1) / n_w;
                        let ang_sl = unsafe { slice::from_raw_parts_mut((ang_ptr as *mut ([f64; 3], Pair)).add(a0), a1 - a0) };
                        for (off, (row, pair)) in ang_sl.iter_mut().enumerate() {
                            let e = a0 + off;
                            if pair.hi.slack > 0. {
                                let [a, b] = ends[e];
                                let d = dx[a][1] - dx[b][1];
                                let eps = Pair::angle_eps(row[0], row[1]);
                                let t_lo = tau_base.max(eps * pair.lo.z);
                                let t_hi = tau_base.max(eps * pair.hi.z);
                                pair.lo.direction(-d, t_lo, frac, &mut st);
                                pair.hi.direction(d, t_hi, frac, &mut st);
                            }
                        }
                    }
                    unsafe { *(p_ptr as *mut [f64; 2]).add(tid) = st; }
                });
                let mut step = [1.0f64, 1.0];
                for t in 0..nw {
                    step[0] = step[0].min(partials[t][0]);
                    step[1] = step[1].min(partials[t][1]);
                }
                return step;
            }
        }

        let mut step = [1.0, 1.0];
        let path = &mut self.path;
        for (i, pairs) in path.boxes.iter_mut().enumerate() {
            for j in 0..2 {
                if pairs[j].hi.slack > 0. {
                    let d = dx[i][j];
                    pairs[j].lo.direction(-d, tau_base, frac, &mut step);
                    pairs[j].hi.direction(d, tau_base, frac, &mut step);
                }
            }
        }
        for (g, pairs) in path.generators.iter_mut().enumerate() {
            let i = self.gen[g][0] as usize;
            for j in 0..2 {
                if pairs[j].hi.slack > 0. {
                    let s = self.gen_step[g][j];
                    let d = s.r - s.inv * dx[i][j + 2];
                    pairs[j].lo.direction(-d, tau_base, frac, &mut step);
                    pairs[j].hi.direction(d, tau_base, frac, &mut step);
                }
            }
        }
        for (e, pair) in path.lines.iter_mut().enumerate() {
            if !self.lines[e][8].is_finite() { continue; }
            let [a, b] = self.ends[e];
            let dx_ab = [dx[a][0], dx[a][1], dx[b][0], dx[b][1]];
            let ts = self.thermal_step[e];
            let jdx0 = dot4(ts.jac[0], dx_ab);
            let jdx1 = dot4(ts.jac[1], dx_ab);
            let q0 = (tau_base - pair[0].z * (pair[0].margin - jdx0)) / ts.denom[0];
            let q1 = (tau_base - pair[1].z * (pair[1].margin - jdx1)) / ts.denom[1];
            let dz0 = (q0 - ts.c[0] * ts.p[2] * q1) * ts.inv_rho;
            let dz1 = (q1 - ts.c[1] * ts.p[2] * q0) * ts.inv_rho;
            pair[0].ds = pair[0].margin - jdx0 - pair[0].slack + ts.p[0] * dz0 + ts.p[2] * dz1;
            pair[1].ds = pair[1].margin - jdx1 - pair[1].slack + ts.p[2] * dz0 + ts.p[1] * dz1;
            pair[0].dz = dz0; pair[1].dz = dz1;
            for j in 0..2 {
                if pair[j].ds < 0. { step[0] = step[0].min(-frac * pair[j].slack / pair[j].ds); }
                if pair[j].dz < 0. { step[1] = step[1].min(-frac * pair[j].z / pair[j].dz); }
            }
        }
        for (e, (row, pair)) in self.angles.iter_mut().enumerate() {
            if pair.hi.slack > 0. {
                let [a, b] = self.ends[e];
                let d = dx[a][1] - dx[b][1];
                let eps = Pair::angle_eps(row[0], row[1]);
                let t_lo = tau_base.max(eps * pair.lo.z);
                let t_hi = tau_base.max(eps * pair.hi.z);
                pair.lo.direction(-d, t_lo, frac, &mut step);
                pair.hi.direction(d, t_hi, frac, &mut step);
            }
        }
        step
    }

    fn eval_directions(
        &mut self,
        dx: &[V],
        tau_box: &[[[f64; 2]; 2]],
        tau_gen: &[[[f64; 2]; 2]],
        tau_line: &[[f64; 2]],
        tau_ang: &[[f64; 2]],
        gen_db: &[[f64; 2]],
        frac: f64,
    ) -> [f64; 2] {
        let n = self.buses.len();
        let ng = self.gen.len();
        let m = self.ends.len();
        let na = self.angles.len();
        let nw_cfg = self.plan.n_threads;

        if m >= 12_000 && nw_cfg > 1 {
            if let Some(pool) = get_pool(nw_cfg) {
                let nw = nw_cfg.min(16);
                let mut partials = [[1.0f64; 2]; 16];
                let p_ptr = partials.as_mut_ptr() as usize;
                let boxes_ptr = self.path.boxes.as_mut_ptr() as usize;
                let gens_ptr = self.path.generators.as_mut_ptr() as usize;
                let lines_p_ptr = self.path.lines.as_mut_ptr() as usize;
                let ang_ptr = self.angles.as_mut_ptr() as usize;
                let gen_bus = &self.gen_bus;
                let gen_step = &self.gen_step;
                let has_rate = &self.line_has_rate;
                let all_rated = self.all_lines_rated;
                let ends = &self.ends;
                let thermal_step = &self.thermal_step;
                pool.run(nw, |tid, n_w| {
                    let mut st = [1.0f64, 1.0f64];
                    let i0 = n * tid / n_w; let i1 = n * (tid + 1) / n_w;
                    let boxes_sl = unsafe { slice::from_raw_parts_mut((boxes_ptr as *mut [Pair; 2]).add(i0), i1 - i0) };
                    for (off, pairs) in boxes_sl.iter_mut().enumerate() {
                        let i = i0 + off;
                        for j in 0..2 {
                            if pairs[j].hi.slack > 0. {
                                let d = dx[i][j];
                                pairs[j].lo.direction(-d, tau_box[i][j][0], frac, &mut st);
                                pairs[j].hi.direction(d, tau_box[i][j][1], frac, &mut st);
                            }
                        }
                    }
                    let g0 = ng * tid / n_w; let g1 = ng * (tid + 1) / n_w;
                    let gens_sl = unsafe { slice::from_raw_parts_mut((gens_ptr as *mut [Pair; 2]).add(g0), g1 - g0) };
                    for (off, pairs) in gens_sl.iter_mut().enumerate() {
                        let g = g0 + off;
                        let i = gen_bus[g] as usize;
                        for j in 0..2 {
                            if pairs[j].hi.slack > 0. {
                                let s = gen_step[g][j];
                                let d = (s.r - s.inv * gen_db[g][j]) - s.inv * dx[i][j + 2];
                                pairs[j].lo.direction(-d, tau_gen[g][j][0], frac, &mut st);
                                pairs[j].hi.direction(d, tau_gen[g][j][1], frac, &mut st);
                            }
                        }
                    }
                    let e0 = m * tid / n_w; let e1 = m * (tid + 1) / n_w;
                    let lp_sl = unsafe { slice::from_raw_parts_mut((lines_p_ptr as *mut [Interior; 2]).add(e0), e1 - e0) };
                    for (off, pair) in lp_sl.iter_mut().enumerate() {
                        let e = e0 + off;
                        if !all_rated && has_rate[e] == 0 { continue; }
                        let [a, b] = ends[e];
                        let dx_ab = [dx[a][0], dx[a][1], dx[b][0], dx[b][1]];
                        let ts = thermal_step[e];
                        let jdx0 = dot4(ts.jac[0], dx_ab);
                        let jdx1 = dot4(ts.jac[1], dx_ab);
                        let q0 = (tau_line[e][0] - pair[0].z * (pair[0].margin - jdx0)) / ts.denom[0];
                        let q1 = (tau_line[e][1] - pair[1].z * (pair[1].margin - jdx1)) / ts.denom[1];
                        let dz0 = (q0 - ts.c[0] * ts.p[2] * q1) * ts.inv_rho;
                        let dz1 = (q1 - ts.c[1] * ts.p[2] * q0) * ts.inv_rho;
                        pair[0].ds = pair[0].margin - jdx0 - pair[0].slack + ts.p[0] * dz0 + ts.p[2] * dz1;
                        pair[1].ds = pair[1].margin - jdx1 - pair[1].slack + ts.p[2] * dz0 + ts.p[1] * dz1;
                        pair[0].dz = dz0; pair[1].dz = dz1;
                        if pair[0].ds < 0. { st[0] = st[0].min(-frac * pair[0].slack / pair[0].ds); }
                        if pair[0].dz < 0. { st[1] = st[1].min(-frac * pair[0].z / pair[0].dz); }
                        if pair[1].ds < 0. { st[0] = st[0].min(-frac * pair[1].slack / pair[1].ds); }
                        if pair[1].dz < 0. { st[1] = st[1].min(-frac * pair[1].z / pair[1].dz); }
                    }
                    if na > 0 {
                        let a0 = na * tid / n_w; let a1 = na * (tid + 1) / n_w;
                        let ang_sl = unsafe { slice::from_raw_parts_mut((ang_ptr as *mut ([f64; 3], Pair)).add(a0), a1 - a0) };
                        for (off, (_row, pair)) in ang_sl.iter_mut().enumerate() {
                            let e = a0 + off;
                            if pair.hi.slack > 0. {
                                let [a, b] = ends[e];
                                let d = dx[a][1] - dx[b][1];
                                pair.lo.direction(-d, tau_ang[e][0], frac, &mut st);
                                pair.hi.direction(d, tau_ang[e][1], frac, &mut st);
                            }
                        }
                    }
                    unsafe { *(p_ptr as *mut [f64; 2]).add(tid) = st; }
                });
                let mut step = [1.0f64, 1.0];
                for t in 0..nw {
                    step[0] = step[0].min(partials[t][0]);
                    step[1] = step[1].min(partials[t][1]);
                }
                return step;
            }
        }

        let mut step = [1.0, 1.0];
        let path = &mut self.path;

        for (i, pairs) in path.boxes.iter_mut().enumerate() {
            for j in 0..2 {
                if pairs[j].hi.slack > 0. {
                    let d = dx[i][j];
                    pairs[j].lo.direction(-d, tau_box[i][j][0], frac, &mut step);
                    pairs[j].hi.direction(d, tau_box[i][j][1], frac, &mut step);
                }
            }
        }
        for (g, pairs) in path.generators.iter_mut().enumerate() {
            let i = self.gen[g][0] as usize;
            for j in 0..2 {
                if pairs[j].hi.slack > 0. {
                    let s = self.gen_step[g][j];
                    let d = (s.r - s.inv * gen_db[g][j]) - s.inv * dx[i][j + 2];
                    pairs[j].lo.direction(-d, tau_gen[g][j][0], frac, &mut step);
                    pairs[j].hi.direction(d, tau_gen[g][j][1], frac, &mut step);
                }
            }
        }
        for (e, pair) in path.lines.iter_mut().enumerate() {
            if !self.lines[e][8].is_finite() { continue; }
            let [a, b] = self.ends[e];
            let dx_ab = [dx[a][0], dx[a][1], dx[b][0], dx[b][1]];
            let ts = self.thermal_step[e];
            let jdx0 = dot4(ts.jac[0], dx_ab);
            let jdx1 = dot4(ts.jac[1], dx_ab);
            let q0 = (tau_line[e][0] - pair[0].z * (pair[0].margin - jdx0)) / ts.denom[0];
            let q1 = (tau_line[e][1] - pair[1].z * (pair[1].margin - jdx1)) / ts.denom[1];
            let dz0 = (q0 - ts.c[0] * ts.p[2] * q1) * ts.inv_rho;
            let dz1 = (q1 - ts.c[1] * ts.p[2] * q0) * ts.inv_rho;
            pair[0].ds = pair[0].margin - jdx0 - pair[0].slack + ts.p[0] * dz0 + ts.p[2] * dz1;
            pair[1].ds = pair[1].margin - jdx1 - pair[1].slack + ts.p[2] * dz0 + ts.p[1] * dz1;
            pair[0].dz = dz0; pair[1].dz = dz1;
            for j in 0..2 {
                if pair[j].ds < 0. { step[0] = step[0].min(-frac * pair[j].slack / pair[j].ds); }
                if pair[j].dz < 0. { step[1] = step[1].min(-frac * pair[j].z / pair[j].dz); }
            }
        }
        for (e, (_row, pair)) in self.angles.iter_mut().enumerate() {
            if pair.hi.slack > 0. {
                let [a, b] = self.ends[e];
                let d = dx[a][1] - dx[b][1];
                pair.lo.direction(-d, tau_ang[e][0], frac, &mut step);
                pair.hi.direction(d, tau_ang[e][1], frac, &mut step);
            }
        }
        step
    }

    fn mehrotra_mcc_step<const RECOVERY: bool>(
        &mut self,
        bus: &mut [[f64; 6]],
        gen: &mut [V],
        err: f64,
        res: f64,
        tol: f64,
        check_res: bool,
        last_alpha: f64,
    ) -> Option<(f64, f64, bool)> {
        let n = self.buses.len();
        let ng = self.gen.len();
        let m = self.ends.len();
        let na = self.angles.len();
        let has_ang = na > 0;
        let nw_cfg = self.plan.n_threads;
        let use_par = m >= 12_000 && nw_cfg > 1;
        let pool_opt = if use_par { get_pool(nw_cfg) } else { None };

        self.dx_cur.copy_from_slice(&self.plan.rhs);

        let mut recompute_adv = false;
        let mut step: [f64; 2];

        if RECOVERY {
            // Fused single-backsolve RECOVERY path: target_rhs = self.path.target was already
            // assembled directly in assemble_affine, eliminating cbld and the second backsolve!
            let tau_base = self.path.target.max(1e-13);
            let mut dx_max = 0.0f64;
            for i in 0..n {
                for j in 0..4 {
                    if !self.dx_cur[i][j].is_finite() { return None; }
                }
                dx_max = dx_max.max(self.dx_cur[i][0].abs()).max(self.dx_cur[i][1].abs());
            }
            // Gated RECOVERY refinement: skip wasted residual checks on well-conditioned steps.
            let need_refine = check_res
                || (self.plan.equilibrated
                    && (err < 1e-2 || dx_max > 2.5 || last_alpha < 0.10 || self.plan.max_diag_val > 1e11));
            if need_refine {
                let mut dx_tmp = std::mem::take(&mut self.dx_cur);
                let rhs_tot = std::mem::take(&mut self.plan.rhs_orig);
                let lin_res = self.plan.refine_solution(&mut dx_tmp, &rhs_tot, err);
                self.dx_cur = dx_tmp;
                self.plan.rhs_orig = rhs_tot;
                if !lin_res.is_finite() || (lin_res > 0.05 * err.max(tol)) {
                    return Some((0.0, 0.0, true));
                }
            }
            let dx_cur = std::mem::take(&mut self.dx_cur);
            step = self.eval_directions_const_tau(&dx_cur, tau_base, 0.995);
            self.dx_cur = dx_cur;
        } else {
            // 1. Single-pass affine predictor + exact 4-term polynomial expansion for mu_aff!
            // Since s + ap_aff*ds >= 0 and z + ad_aff*dz >= 0 for all interior constraints,
            // sum((s+ap*ds)(z+ad*dz)) = P00 + ap*P10 + ad*P01 + ap*ad*P11 (eliminates Pass 2!).
            let mut aff_step = [1.0f64, 1.0];
            let mut p00 = 0.0f64;
            let mut p10 = 0.0f64;
            let mut p01 = 0.0f64;
            let mut p11 = 0.0f64;
            let mut count = 0usize;
            if let Some(pool) = pool_opt {
                let nw = nw_cfg.min(16);
                let mut partials = [([1.0f64; 2], [0.0f64; 4], 0usize); 16];
                let p_ptr = partials.as_mut_ptr() as usize;
                let dx = &self.dx_cur;
                let boxes_ptr = self.path.boxes.as_mut_ptr() as usize;
                let gens_ptr = self.path.generators.as_mut_ptr() as usize;
                let lines_p_ptr = self.path.lines.as_mut_ptr() as usize;
                let ang_ptr = self.angles.as_mut_ptr() as usize;
                let gen_bus = &self.gen_bus;
                let gen_step = &self.gen_step;
                let has_rate = &self.line_has_rate;
                let all_rated = self.all_lines_rated;
                let ends = &self.ends;
                let thermal_step = &self.thermal_step;
                pool.run(nw, |tid, n_w| {
                    let mut st = [1.0f64, 1.0f64];
                    let mut q00 = 0.0f64; let mut q10 = 0.0f64;
                    let mut q01 = 0.0f64; let mut q11 = 0.0f64;
                    let mut cnt = 0usize;
                    let i0 = n * tid / n_w; let i1 = n * (tid + 1) / n_w;
                    let boxes_sl = unsafe { slice::from_raw_parts_mut((boxes_ptr as *mut [Pair; 2]).add(i0), i1 - i0) };
                    for (off, pairs) in boxes_sl.iter_mut().enumerate() {
                        let i = i0 + off;
                        for j in 0..2 {
                            if pairs[j].hi.slack > 0. {
                                let d = dx[i][j];
                                pairs[j].lo.direction(-d, 0.0, 1.0, &mut st);
                                pairs[j].hi.direction(d, 0.0, 1.0, &mut st);
                                let lo = &pairs[j].lo; let hi = &pairs[j].hi;
                                q00 += lo.slack * lo.z + hi.slack * hi.z;
                                q10 += lo.z * lo.ds + hi.z * hi.ds;
                                q01 += lo.slack * lo.dz + hi.slack * hi.dz;
                                q11 += lo.ds * lo.dz + hi.ds * hi.dz;
                                cnt += 2;
                            }
                        }
                    }
                    let g0 = ng * tid / n_w; let g1 = ng * (tid + 1) / n_w;
                    let gens_sl = unsafe { slice::from_raw_parts_mut((gens_ptr as *mut [Pair; 2]).add(g0), g1 - g0) };
                    for (off, pairs) in gens_sl.iter_mut().enumerate() {
                        let g = g0 + off;
                        let i = gen_bus[g] as usize;
                        for j in 0..2 {
                            if pairs[j].hi.slack > 0. {
                                let s = gen_step[g][j];
                                let d = s.r - s.inv * dx[i][j + 2];
                                pairs[j].lo.direction(-d, 0.0, 1.0, &mut st);
                                pairs[j].hi.direction(d, 0.0, 1.0, &mut st);
                                let lo = &pairs[j].lo; let hi = &pairs[j].hi;
                                q00 += lo.slack * lo.z + hi.slack * hi.z;
                                q10 += lo.z * lo.ds + hi.z * hi.ds;
                                q01 += lo.slack * lo.dz + hi.slack * hi.dz;
                                q11 += lo.ds * lo.dz + hi.ds * hi.dz;
                                cnt += 2;
                            }
                        }
                    }
                    let e0 = m * tid / n_w; let e1 = m * (tid + 1) / n_w;
                    let lp_sl = unsafe { slice::from_raw_parts_mut((lines_p_ptr as *mut [Interior; 2]).add(e0), e1 - e0) };
                    for (off, pair) in lp_sl.iter_mut().enumerate() {
                        let e = e0 + off;
                        if !all_rated && has_rate[e] == 0 { continue; }
                        let [a, b] = ends[e];
                        let dx_ab = [dx[a][0], dx[a][1], dx[b][0], dx[b][1]];
                        let ts = thermal_step[e];
                        let jdx0 = dot4(ts.jac[0], dx_ab);
                        let jdx1 = dot4(ts.jac[1], dx_ab);
                        let q0 = (-pair[0].z * (pair[0].margin - jdx0)) / ts.denom[0];
                        let q1 = (-pair[1].z * (pair[1].margin - jdx1)) / ts.denom[1];
                        let dz0 = (q0 - ts.c[0] * ts.p[2] * q1) * ts.inv_rho;
                        let dz1 = (q1 - ts.c[1] * ts.p[2] * q0) * ts.inv_rho;
                        let ds0 = pair[0].margin - jdx0 - pair[0].slack + ts.p[0] * dz0 + ts.p[2] * dz1;
                        let ds1 = pair[1].margin - jdx1 - pair[1].slack + ts.p[2] * dz0 + ts.p[1] * dz1;
                        pair[0].ds = ds0; pair[1].ds = ds1;
                        pair[0].dz = dz0; pair[1].dz = dz1;
                        if ds0 < 0. { st[0] = st[0].min(-pair[0].slack / ds0); }
                        if dz0 < 0. { st[1] = st[1].min(-pair[0].z / dz0); }
                        if ds1 < 0. { st[0] = st[0].min(-pair[1].slack / ds1); }
                        if dz1 < 0. { st[1] = st[1].min(-pair[1].z / dz1); }
                        q00 += pair[0].slack * pair[0].z + pair[1].slack * pair[1].z;
                        q10 += pair[0].z * ds0 + pair[1].z * ds1;
                        q01 += pair[0].slack * dz0 + pair[1].slack * dz1;
                        q11 += ds0 * dz0 + ds1 * dz1;
                        cnt += 2;
                    }
                    if na > 0 {
                        let a0 = na * tid / n_w; let a1 = na * (tid + 1) / n_w;
                        let ang_sl = unsafe { slice::from_raw_parts_mut((ang_ptr as *mut ([f64; 3], Pair)).add(a0), a1 - a0) };
                        for (off, (row, pair)) in ang_sl.iter_mut().enumerate() {
                            let e = a0 + off;
                            if pair.hi.slack > 0. {
                                let [a, b] = ends[e];
                                let d = dx[a][1] - dx[b][1];
                                pair.lo.direction(-d, 0.0, 1.0, &mut st);
                                pair.hi.direction(d, 0.0, 1.0, &mut st);
                                let eps = Pair::angle_eps(row[0], row[1]);
                                let lo = &pair.lo; let hi = &pair.hi;
                                let s_lo = (lo.slack - eps).max(0.0);
                                let s_hi = (hi.slack - eps).max(0.0);
                                q00 += s_lo * lo.z + s_hi * hi.z;
                                q10 += lo.z * lo.ds + hi.z * hi.ds;
                                q01 += s_lo * lo.dz + s_hi * hi.dz;
                                q11 += lo.ds * lo.dz + hi.ds * hi.dz;
                                cnt += 2;
                            }
                        }
                    }
                    unsafe { *(p_ptr as *mut ([f64; 2], [f64; 4], usize)).add(tid) = (st, [q00, q10, q01, q11], cnt); }
                });
                for t in 0..nw {
                    aff_step[0] = aff_step[0].min(partials[t].0[0]);
                    aff_step[1] = aff_step[1].min(partials[t].0[1]);
                    p00 += partials[t].1[0];
                    p10 += partials[t].1[1];
                    p01 += partials[t].1[2];
                    p11 += partials[t].1[3];
                    count += partials[t].2;
                }
            } else {
                let dx = &self.dx_cur;
                let path = &mut self.path;
                for (i, pairs) in path.boxes.iter_mut().enumerate() {
                    for j in 0..2 {
                        if pairs[j].hi.slack > 0. {
                            let d = dx[i][j];
                            pairs[j].lo.direction(-d, 0.0, 1.0, &mut aff_step);
                            pairs[j].hi.direction(d, 0.0, 1.0, &mut aff_step);
                            let lo = &pairs[j].lo; let hi = &pairs[j].hi;
                            p00 += lo.slack * lo.z + hi.slack * hi.z;
                            p10 += lo.z * lo.ds + hi.z * hi.ds;
                            p01 += lo.slack * lo.dz + hi.slack * hi.dz;
                            p11 += lo.ds * lo.dz + hi.ds * hi.dz;
                            count += 2;
                        }
                    }
                }
                for (g, pairs) in path.generators.iter_mut().enumerate() {
                    let i = self.gen[g][0] as usize;
                    for j in 0..2 {
                        if pairs[j].hi.slack > 0. {
                            let s = self.gen_step[g][j];
                            let d = s.r - s.inv * dx[i][j + 2];
                            pairs[j].lo.direction(-d, 0.0, 1.0, &mut aff_step);
                            pairs[j].hi.direction(d, 0.0, 1.0, &mut aff_step);
                            let lo = &pairs[j].lo; let hi = &pairs[j].hi;
                            p00 += lo.slack * lo.z + hi.slack * hi.z;
                            p10 += lo.z * lo.ds + hi.z * hi.ds;
                            p01 += lo.slack * lo.dz + hi.slack * hi.dz;
                            p11 += lo.ds * lo.dz + hi.ds * hi.dz;
                            count += 2;
                        }
                    }
                }
                for (e, pair) in path.lines.iter_mut().enumerate() {
                    if !self.lines[e][8].is_finite() { continue; }
                    let [a, b] = self.ends[e];
                    let dx_ab = [dx[a][0], dx[a][1], dx[b][0], dx[b][1]];
                    let ts = self.thermal_step[e];
                    let jdx0 = dot4(ts.jac[0], dx_ab);
                    let jdx1 = dot4(ts.jac[1], dx_ab);
                    let q0 = (-pair[0].z * (pair[0].margin - jdx0)) / ts.denom[0];
                    let q1 = (-pair[1].z * (pair[1].margin - jdx1)) / ts.denom[1];
                    let dz0 = (q0 - ts.c[0] * ts.p[2] * q1) * ts.inv_rho;
                    let dz1 = (q1 - ts.c[1] * ts.p[2] * q0) * ts.inv_rho;
                    let ds0 = pair[0].margin - jdx0 - pair[0].slack + ts.p[0] * dz0 + ts.p[2] * dz1;
                    let ds1 = pair[1].margin - jdx1 - pair[1].slack + ts.p[2] * dz0 + ts.p[1] * dz1;
                    pair[0].ds = ds0; pair[1].ds = ds1;
                    pair[0].dz = dz0; pair[1].dz = dz1;
                    if ds0 < 0. { aff_step[0] = aff_step[0].min(-pair[0].slack / ds0); }
                    if dz0 < 0. { aff_step[1] = aff_step[1].min(-pair[0].z / dz0); }
                    if ds1 < 0. { aff_step[0] = aff_step[0].min(-pair[1].slack / ds1); }
                    if dz1 < 0. { aff_step[1] = aff_step[1].min(-pair[1].z / dz1); }
                    p00 += pair[0].slack * pair[0].z + pair[1].slack * pair[1].z;
                    p10 += pair[0].z * ds0 + pair[1].z * ds1;
                    p01 += pair[0].slack * dz0 + pair[1].slack * dz1;
                    p11 += ds0 * dz0 + ds1 * dz1;
                    count += 2;
                }
                for (e, (row, pair)) in self.angles.iter_mut().enumerate() {
                    if pair.hi.slack > 0. {
                        let [a, b] = self.ends[e];
                        let d = dx[a][1] - dx[b][1];
                        pair.lo.direction(-d, 0.0, 1.0, &mut aff_step);
                        pair.hi.direction(d, 0.0, 1.0, &mut aff_step);
                        let eps = Pair::angle_eps(row[0], row[1]);
                        let lo = &pair.lo; let hi = &pair.hi;
                        let s_lo = (lo.slack - eps).max(0.0);
                        let s_hi = (hi.slack - eps).max(0.0);
                        p00 += s_lo * lo.z + s_hi * hi.z;
                        p10 += lo.z * lo.ds + hi.z * hi.ds;
                        p01 += s_lo * lo.dz + s_hi * hi.dz;
                        p11 += lo.ds * lo.dz + hi.ds * hi.dz;
                        count += 2;
                    }
                }
            }

            // 2. O(1) affine predicted complementarity mu_aff from exact 4-term polynomial!
            let (ap_aff, ad_aff) = (aff_step[0], aff_step[1]);
            let prod = p00;
            let prod_aff = (p00 + ap_aff * p10 + ad_aff * p01 + ap_aff * ad_aff * p11).max(0.0);

            let mu = (prod / (count.max(1) as f64)).max(1e-13);
            let mu_aff = (prod_aff / (count.max(1) as f64)).max(0.0);
            let ratio = (mu_aff / mu).clamp(0.0, 1.0);
            let mut sigma = ratio * ratio * ratio;
            let nonconvex_step = self.plan.local_shifts * 200 > n && err > 5e-2;
            let barrier_floor = err > 5e-2 && mu < 1e-4 * err.min(10.0);
            let sigma_min = if barrier_floor {
                0.25
            } else if nonconvex_step {
                0.15
            } else if err > 5e-2 && mu < 1e-2 {
                0.05
            } else {
                1e-4
            };
            let sigma_max = if barrier_floor || nonconvex_step { 0.85 } else { 0.70 };
            sigma = sigma.clamp(sigma_min, sigma_max);
            let tau_base = (sigma * mu).max(1e-13);
            let aff_prod = ap_aff * ad_aff;
            let w_me = if barrier_floor || nonconvex_step {
                (aff_prod * 1.5).min(0.8)
            } else {
                (aff_prod * 2.5).min(1.0)
            };
            let tau_cap = 8.0 * tau_base.max(mu);

            // 3. Build Mehrotra corrector delta-RHS (parallel bus-gather when large!)
            if let Some(pool) = pool_opt {
                let nw = nw_cfg.min(16);
                let has_rate = &self.line_has_rate;
                let all_rated = self.all_lines_rated;
                let lines_p = &self.path.lines;
                let thermal_step = &self.thermal_step;
                let angles = &self.angles;
                let tau_line_ptr = self.tau_line.as_mut_ptr() as usize;
                let tau_ang_ptr = self.tau_ang.as_mut_ptr() as usize;
                let bdr_ptr = self.branch_dr.as_mut_ptr() as usize;

                // Pass 3a: Parallel branch thermal + angle deltas -> branch_dr[e]
                pool.run(nw, |tid, n_w| {
                    let e0 = m * tid / n_w; let e1 = m * (tid + 1) / n_w;
                    let tl_sl = unsafe { slice::from_raw_parts_mut((tau_line_ptr as *mut [f64; 2]).add(e0), e1 - e0) };
                    let bdr_sl = unsafe { slice::from_raw_parts_mut((bdr_ptr as *mut [f64; 4]).add(e0), e1 - e0) };
                    for off in 0..(e1 - e0) {
                        let e = e0 + off;
                        let mut dr = [0.0f64; 4];
                        if all_rated || has_rate[e] != 0 {
                            let pair = &lines_p[e];
                            let t0 = (tau_base - w_me * pair[0].ds * pair[0].dz).clamp(0.0, tau_cap);
                            let t1 = (tau_base - w_me * pair[1].ds * pair[1].dz).clamp(0.0, tau_cap);
                            tl_sl[off] = [t0, t1];
                            let ts = thermal_step[e];
                            let dq0 = t0 / ts.denom[0]; let dq1 = t1 / ts.denom[1];
                            let db0 = (dq0 - ts.c[0] * ts.p[2] * dq1) * ts.inv_rho;
                            let db1 = (dq1 - ts.c[1] * ts.p[2] * dq0) * ts.inv_rho;
                            dr[0] -= db0 * ts.jac[0][0] + db1 * ts.jac[1][0];
                            dr[1] -= db0 * ts.jac[0][1] + db1 * ts.jac[1][1];
                            dr[2] -= db0 * ts.jac[0][2] + db1 * ts.jac[1][2];
                            dr[3] -= db0 * ts.jac[0][3] + db1 * ts.jac[1][3];
                        }
                        if has_ang {
                            let (row, pair) = &angles[e];
                            if pair.hi.slack > 0. {
                                let eps = Pair::angle_eps(row[0], row[1]);
                                let f_lo = eps * pair.lo.z; let f_hi = eps * pair.hi.z;
                                let t_lo = (tau_base - w_me * pair.lo.ds * pair.lo.dz).clamp(f_lo, tau_cap.max(f_lo));
                                let t_hi = (tau_base - w_me * pair.hi.ds * pair.hi.dz).clamp(f_hi, tau_cap.max(f_hi));
                                unsafe { *(tau_ang_ptr as *mut [f64; 2]).add(e) = [t_lo, t_hi]; }
                                let db = t_hi * pair.hi.inv_denom - t_lo * pair.lo.inv_denom;
                                dr[1] -= db; dr[3] += db;
                            }
                        }
                        bdr_sl[off] = dr;
                    }
                });

                // Pass 3b: Parallel bus-gather (boxes + branch_dr + gens -> rhs_cor & rhs_total)
                let boxes = &self.path.boxes;
                let gens_p = &self.path.generators;
                let gen_step = &self.gen_step;
                let be_ptr = &self.bus_edge_ptr;
                let be_idx = &self.bus_edge_idx;
                let bg_ptr = &self.bus_gen_ptr;
                let bg_idx = &self.bus_gen_idx;
                let branch_dr = &self.branch_dr;
                let rhs_orig = &self.plan.rhs_orig;
                let tau_box_ptr = self.tau_box.as_mut_ptr() as usize;
                let tau_gen_ptr = self.tau_gen.as_mut_ptr() as usize;
                let gen_db_ptr = self.gen_db.as_mut_ptr() as usize;
                let rhs_cor_ptr = self.rhs_cor.as_mut_ptr() as usize;
                let rhs_tot_ptr = self.rhs_total.as_mut_ptr() as usize;

                pool.run(nw, |tid, n_w| {
                    let i0 = n * tid / n_w; let i1 = n * (tid + 1) / n_w;
                    let tb_sl = unsafe { slice::from_raw_parts_mut((tau_box_ptr as *mut [[f64; 2]; 2]).add(i0), i1 - i0) };
                    let rc_sl = unsafe { slice::from_raw_parts_mut((rhs_cor_ptr as *mut V).add(i0), i1 - i0) };
                    let rt_sl = unsafe { slice::from_raw_parts_mut((rhs_tot_ptr as *mut V).add(i0), i1 - i0) };
                    for off in 0..(i1 - i0) {
                        let i = i0 + off;
                        let mut rc = [0.0f64; 4];
                        for j in 0..2 {
                            let pair = &boxes[i][j];
                            if pair.hi.slack > 0. {
                                let t_lo = (tau_base - w_me * pair.lo.ds * pair.lo.dz).clamp(0.0, tau_cap);
                                let t_hi = (tau_base - w_me * pair.hi.ds * pair.hi.dz).clamp(0.0, tau_cap);
                                tb_sl[off][j] = [t_lo, t_hi];
                                rc[j] -= t_hi * pair.hi.inv_denom - t_lo * pair.lo.inv_denom;
                            }
                        }
                        let es = be_ptr[i] as usize; let ee = be_ptr[i + 1] as usize;
                        for p in es..ee {
                            let code = be_idx[p];
                            let dr = branch_dr[(code >> 1) as usize];
                            if (code & 1) == 0 {
                                rc[0] += dr[0]; rc[1] += dr[1];
                            } else {
                                rc[0] += dr[2]; rc[1] += dr[3];
                            }
                        }
                        let gs_p = bg_ptr[i] as usize; let ge_p = bg_ptr[i + 1] as usize;
                        for p in gs_p..ge_p {
                            let g = bg_idx[p] as usize;
                            let tg = unsafe { &mut *(tau_gen_ptr as *mut [[f64; 2]; 2]).add(g) };
                            let gdb = unsafe { &mut *(gen_db_ptr as *mut [f64; 2]).add(g) };
                            for j in 0..2 {
                                let pair = &gens_p[g][j];
                                if pair.hi.slack > 0. {
                                    let t_lo = (tau_base - w_me * pair.lo.ds * pair.lo.dz).clamp(0.0, tau_cap);
                                    let t_hi = (tau_base - w_me * pair.hi.ds * pair.hi.dz).clamp(0.0, tau_cap);
                                    tg[j] = [t_lo, t_hi];
                                    let db = t_hi * pair.hi.inv_denom - t_lo * pair.lo.inv_denom;
                                    gdb[j] = db;
                                    rc[j + 2] += db * gen_step[g][j].inv;
                                } else {
                                    gdb[j] = 0.0;
                                }
                            }
                        }
                        rc_sl[off] = rc;
                        let ro = rhs_orig[i];
                        rt_sl[off] = [ro[0] + rc[0], ro[1] + rc[1], ro[2] + rc[2], ro[3] + rc[3]];
                    }
                });
            } else {
                self.rhs_cor.fill([0.0; 4]);
                self.gen_db.fill([0.0; 2]);
                for i in 0..n {
                    for j in 0..2 {
                        let pair = &self.path.boxes[i][j];
                        if pair.hi.slack > 0. {
                            let t_lo = (tau_base - w_me * pair.lo.ds * pair.lo.dz).clamp(0.0, tau_cap);
                            let t_hi = (tau_base - w_me * pair.hi.ds * pair.hi.dz).clamp(0.0, tau_cap);
                            self.tau_box[i][j] = [t_lo, t_hi];
                            self.rhs_cor[i][j] -= t_hi * pair.hi.inv_denom - t_lo * pair.lo.inv_denom;
                        }
                    }
                }
                for g in 0..ng {
                    let i = self.gen[g][0] as usize;
                    for j in 0..2 {
                        let pair = &self.path.generators[g][j];
                        if pair.hi.slack > 0. {
                            let t_lo = (tau_base - w_me * pair.lo.ds * pair.lo.dz).clamp(0.0, tau_cap);
                            let t_hi = (tau_base - w_me * pair.hi.ds * pair.hi.dz).clamp(0.0, tau_cap);
                            self.tau_gen[g][j] = [t_lo, t_hi];
                            let db = t_hi * pair.hi.inv_denom - t_lo * pair.lo.inv_denom;
                            self.gen_db[g][j] = db;
                            self.rhs_cor[i][j + 2] += db * self.gen_step[g][j].inv;
                        }
                    }
                }
                for e in 0..m {
                    if !self.lines[e][8].is_finite() { continue; }
                    let pair = &self.path.lines[e];
                    let t0 = (tau_base - w_me * pair[0].ds * pair[0].dz).clamp(0.0, tau_cap);
                    let t1 = (tau_base - w_me * pair[1].ds * pair[1].dz).clamp(0.0, tau_cap);
                    self.tau_line[e] = [t0, t1];
                    let ts = self.thermal_step[e];
                    let dq0 = t0 / ts.denom[0]; let dq1 = t1 / ts.denom[1];
                    let db0 = (dq0 - ts.c[0] * ts.p[2] * dq1) * ts.inv_rho;
                    let db1 = (dq1 - ts.c[1] * ts.p[2] * dq0) * ts.inv_rho;
                    let [a, b] = self.ends[e];
                    self.rhs_cor[a][0] -= db0 * ts.jac[0][0] + db1 * ts.jac[1][0];
                    self.rhs_cor[a][1] -= db0 * ts.jac[0][1] + db1 * ts.jac[1][1];
                    self.rhs_cor[b][0] -= db0 * ts.jac[0][2] + db1 * ts.jac[1][2];
                    self.rhs_cor[b][1] -= db0 * ts.jac[0][3] + db1 * ts.jac[1][3];
                }
                if has_ang {
                    for e in 0..m {
                        let (row, pair) = &self.angles[e];
                        if pair.hi.slack > 0. {
                            let eps = Pair::angle_eps(row[0], row[1]);
                            let f_lo = eps * pair.lo.z; let f_hi = eps * pair.hi.z;
                            let t_lo = (tau_base - w_me * pair.lo.ds * pair.lo.dz).clamp(f_lo, tau_cap.max(f_lo));
                            let t_hi = (tau_base - w_me * pair.hi.ds * pair.hi.dz).clamp(f_hi, tau_cap.max(f_hi));
                            self.tau_ang[e] = [t_lo, t_hi];
                            let db = t_hi * pair.hi.inv_denom - t_lo * pair.lo.inv_denom;
                            let [a, b] = self.ends[e];
                            self.rhs_cor[a][1] -= db; self.rhs_cor[b][1] += db;
                        }
                    }
                }
                for i in 0..n {
                    for j in 0..4 { self.rhs_total[i][j] = self.plan.rhs_orig[i][j] + self.rhs_cor[i][j]; }
                }
            }

            self.plan.solve_with_factors(&mut self.rhs_cor);
            let mut dx_max = 0.0f64;
            for i in 0..n {
                for j in 0..4 {
                    let v = self.dx_cur[i][j] + self.rhs_cor[i][j];
                    if !v.is_finite() { return None; }
                    self.dx_cur[i][j] = v;
                }
                dx_max = dx_max.max(self.dx_cur[i][0].abs()).max(self.dx_cur[i][1].abs());
            }

            let need_refine = check_res
                || (self.plan.equilibrated
                    && (err < 1e-2 || dx_max > 2.5 || last_alpha < 0.10 || self.plan.max_diag_val > 1e12));
            if need_refine {
                let mut dx_tmp = std::mem::take(&mut self.dx_cur);
                let rhs_tot = std::mem::take(&mut self.rhs_total);
                let lin_res = self.plan.refine_solution(&mut dx_tmp, &rhs_tot, err);
                self.dx_cur = dx_tmp;
                self.rhs_total = rhs_tot;
                if !lin_res.is_finite() || (lin_res > 0.05 * err.max(tol)) {
                    return Some((0.0, 0.0, true));
                }
            }

            let dx_cur = std::mem::take(&mut self.dx_cur);
            let tau_box = std::mem::take(&mut self.tau_box);
            let tau_gen = std::mem::take(&mut self.tau_gen);
            let tau_line = std::mem::take(&mut self.tau_line);
            let tau_ang = std::mem::take(&mut self.tau_ang);
            let gen_db = std::mem::take(&mut self.gen_db);
            step = self.eval_directions(&dx_cur, &tau_box, &tau_gen, &tau_line, &tau_ang, &gen_db, 0.995);
            self.dx_cur = dx_cur; self.tau_box = tau_box; self.tau_gen = tau_gen;
            self.tau_line = tau_line; self.tau_ang = tau_ang; self.gen_db = gen_db;

            // 4. One-sided lower-only Gondzio MCC (with double-negative guard & parallel RHS build!)
            let alpha_min = step[0].min(step[1]);
            if alpha_min > 0.02 && alpha_min < 0.80 {
                let delta_a = (0.10_f64).max(0.25 * (1.0 - alpha_min));
                let ap_try = (step[0] + delta_a).min(1.0);
                let ad_try = (step[1] + delta_a).min(1.0);
                let lo_box = 0.1 * tau_base;
                let dtau_lim = 5.0 * tau_base.max(1e-12);

                let any_nz: bool = if let Some(pool) = pool_opt {
                    let nw = nw_cfg.min(16);
                    let any_flag = AtomicBool::new(false);
                    let has_rate = &self.line_has_rate;
                    let all_rated = self.all_lines_rated;
                    let lines_p = &self.path.lines;
                    let thermal_step = &self.thermal_step;
                    let angles = &self.angles;
                    let tau_line = &self.tau_line;
                    let tau_ang = &self.tau_ang;
                    let tl_try_ptr = self.tau_line_try.as_mut_ptr() as usize;
                    let ta_try_ptr = self.tau_ang_try.as_mut_ptr() as usize;
                    let bdr_ptr = self.branch_dr.as_mut_ptr() as usize;

                    pool.run(nw, |tid, n_w| {
                        let e0 = m * tid / n_w; let e1 = m * (tid + 1) / n_w;
                        let tl_sl = unsafe { slice::from_raw_parts_mut((tl_try_ptr as *mut [f64; 2]).add(e0), e1 - e0) };
                        let bdr_sl = unsafe { slice::from_raw_parts_mut((bdr_ptr as *mut [f64; 4]).add(e0), e1 - e0) };
                        let mut local_nz = false;
                        for off in 0..(e1 - e0) {
                            let e = e0 + off;
                            let mut dr = [0.0f64; 4];
                            if all_rated || has_rate[e] != 0 {
                                let pair = &lines_p[e];
                                let dt0 = mcc_dt(pair[0].slack + ap_try * pair[0].ds, pair[0].z + ad_try * pair[0].dz, lo_box, dtau_lim);
                                let dt1 = mcc_dt(pair[1].slack + ap_try * pair[1].ds, pair[1].z + ad_try * pair[1].dz, lo_box, dtau_lim);
                                let base = tau_line[e];
                                tl_sl[off] = [base[0] + dt0, base[1] + dt1];
                                if dt0 != 0.0 || dt1 != 0.0 {
                                    local_nz = true;
                                    let ts = thermal_step[e];
                                    let dq0 = dt0 / ts.denom[0]; let dq1 = dt1 / ts.denom[1];
                                    let db0 = (dq0 - ts.c[0] * ts.p[2] * dq1) * ts.inv_rho;
                                    let db1 = (dq1 - ts.c[1] * ts.p[2] * dq0) * ts.inv_rho;
                                    dr[0] -= db0 * ts.jac[0][0] + db1 * ts.jac[1][0];
                                    dr[1] -= db0 * ts.jac[0][1] + db1 * ts.jac[1][1];
                                    dr[2] -= db0 * ts.jac[0][2] + db1 * ts.jac[1][2];
                                    dr[3] -= db0 * ts.jac[0][3] + db1 * ts.jac[1][3];
                                }
                            }
                            if has_ang {
                                let (row, pair) = &angles[e];
                                if pair.hi.slack > 0. {
                                    let eps = Pair::angle_eps(row[0], row[1]);
                                    let lo_a0 = lo_box.max(eps * pair.lo.z);
                                    let lo_a1 = lo_box.max(eps * pair.hi.z);
                                    let dt_lo = mcc_dt(pair.lo.slack + ap_try * pair.lo.ds, pair.lo.z + ad_try * pair.lo.dz, lo_a0, dtau_lim);
                                    let dt_hi = mcc_dt(pair.hi.slack + ap_try * pair.hi.ds, pair.hi.z + ad_try * pair.hi.dz, lo_a1, dtau_lim);
                                    let base = tau_ang[e];
                                    unsafe { *(ta_try_ptr as *mut [f64; 2]).add(e) = [base[0] + dt_lo, base[1] + dt_hi]; }
                                    if dt_lo != 0.0 || dt_hi != 0.0 {
                                        local_nz = true;
                                        let db = dt_hi * pair.hi.inv_denom - dt_lo * pair.lo.inv_denom;
                                        dr[1] -= db; dr[3] += db;
                                    }
                                }
                            }
                            bdr_sl[off] = dr;
                        }
                        if local_nz { any_flag.store(true, Ordering::Relaxed); }
                    });

                    let boxes = &self.path.boxes;
                    let gens_p = &self.path.generators;
                    let gen_step = &self.gen_step;
                    let tau_box = &self.tau_box;
                    let tau_gen = &self.tau_gen;
                    let gen_db = &self.gen_db;
                    let be_ptr = &self.bus_edge_ptr;
                    let be_idx = &self.bus_edge_idx;
                    let bg_ptr = &self.bus_gen_ptr;
                    let bg_idx = &self.bus_gen_idx;
                    let branch_dr = &self.branch_dr;
                    let tb_try_ptr = self.tau_box_try.as_mut_ptr() as usize;
                    let tg_try_ptr = self.tau_gen_try.as_mut_ptr() as usize;
                    let gdb_try_ptr = self.gen_db_try.as_mut_ptr() as usize;
                    let rhs_cor_ptr = self.rhs_cor.as_mut_ptr() as usize;

                    pool.run(nw, |tid, n_w| {
                        let i0 = n * tid / n_w; let i1 = n * (tid + 1) / n_w;
                        let tb_sl = unsafe { slice::from_raw_parts_mut((tb_try_ptr as *mut [[f64; 2]; 2]).add(i0), i1 - i0) };
                        let rc_sl = unsafe { slice::from_raw_parts_mut((rhs_cor_ptr as *mut V).add(i0), i1 - i0) };
                        let mut local_nz = false;
                        for off in 0..(i1 - i0) {
                            let i = i0 + off;
                            let mut rc = [0.0f64; 4];
                            for j in 0..2 {
                                let pair = &boxes[i][j];
                                if pair.hi.slack > 0. {
                                    let dt_lo = mcc_dt(pair.lo.slack + ap_try * pair.lo.ds, pair.lo.z + ad_try * pair.lo.dz, lo_box, dtau_lim);
                                    let dt_hi = mcc_dt(pair.hi.slack + ap_try * pair.hi.ds, pair.hi.z + ad_try * pair.hi.dz, lo_box, dtau_lim);
                                    let base = tau_box[i][j];
                                    tb_sl[off][j] = [base[0] + dt_lo, base[1] + dt_hi];
                                    if dt_lo != 0.0 || dt_hi != 0.0 {
                                        local_nz = true;
                                        rc[j] -= dt_hi * pair.hi.inv_denom - dt_lo * pair.lo.inv_denom;
                                    }
                                }
                            }
                            let es = be_ptr[i] as usize; let ee = be_ptr[i + 1] as usize;
                            for p in es..ee {
                                let code = be_idx[p];
                                let dr = branch_dr[(code >> 1) as usize];
                                if (code & 1) == 0 {
                                    rc[0] += dr[0]; rc[1] += dr[1];
                                } else {
                                    rc[0] += dr[2]; rc[1] += dr[3];
                                }
                            }
                            let gs_p = bg_ptr[i] as usize; let ge_p = bg_ptr[i + 1] as usize;
                            for p in gs_p..ge_p {
                                let g = bg_idx[p] as usize;
                                let tg_t = unsafe { &mut *(tg_try_ptr as *mut [[f64; 2]; 2]).add(g) };
                                let gdb_t = unsafe { &mut *(gdb_try_ptr as *mut [f64; 2]).add(g) };
                                for j in 0..2 {
                                    let pair = &gens_p[g][j];
                                    if pair.hi.slack > 0. {
                                        let dt_lo = mcc_dt(pair.lo.slack + ap_try * pair.lo.ds, pair.lo.z + ad_try * pair.lo.dz, lo_box, dtau_lim);
                                        let dt_hi = mcc_dt(pair.hi.slack + ap_try * pair.hi.ds, pair.hi.z + ad_try * pair.hi.dz, lo_box, dtau_lim);
                                        let base = tau_gen[g][j];
                                        tg_t[j] = [base[0] + dt_lo, base[1] + dt_hi];
                                        if dt_lo != 0.0 || dt_hi != 0.0 {
                                            local_nz = true;
                                            let ddb = dt_hi * pair.hi.inv_denom - dt_lo * pair.lo.inv_denom;
                                            gdb_t[j] = gen_db[g][j] + ddb;
                                            rc[j + 2] += ddb * gen_step[g][j].inv;
                                        } else {
                                            gdb_t[j] = gen_db[g][j];
                                        }
                                    } else {
                                        gdb_t[j] = gen_db[g][j];
                                    }
                                }
                            }
                            rc_sl[off] = rc;
                        }
                        if local_nz { any_flag.store(true, Ordering::Relaxed); }
                    });
                    any_flag.load(Ordering::Relaxed)
                } else {
                    self.rhs_cor.fill([0.0; 4]);
                    let mut nz = false;
                    for i in 0..n {
                        for j in 0..2 {
                            let pair = &self.path.boxes[i][j];
                            if pair.hi.slack > 0. {
                                let dt_lo = mcc_dt(pair.lo.slack + ap_try * pair.lo.ds, pair.lo.z + ad_try * pair.lo.dz, lo_box, dtau_lim);
                                let dt_hi = mcc_dt(pair.hi.slack + ap_try * pair.hi.ds, pair.hi.z + ad_try * pair.hi.dz, lo_box, dtau_lim);
                                let base = self.tau_box[i][j];
                                self.tau_box_try[i][j] = [base[0] + dt_lo, base[1] + dt_hi];
                                if dt_lo != 0.0 || dt_hi != 0.0 {
                                    nz = true;
                                    self.rhs_cor[i][j] -= dt_hi * pair.hi.inv_denom - dt_lo * pair.lo.inv_denom;
                                }
                            }
                        }
                    }
                    for g in 0..ng {
                        let i = self.gen[g][0] as usize;
                        for j in 0..2 {
                            let pair = &self.path.generators[g][j];
                            if pair.hi.slack > 0. {
                                let dt_lo = mcc_dt(pair.lo.slack + ap_try * pair.lo.ds, pair.lo.z + ad_try * pair.lo.dz, lo_box, dtau_lim);
                                let dt_hi = mcc_dt(pair.hi.slack + ap_try * pair.hi.ds, pair.hi.z + ad_try * pair.hi.dz, lo_box, dtau_lim);
                                let base = self.tau_gen[g][j];
                                self.tau_gen_try[g][j] = [base[0] + dt_lo, base[1] + dt_hi];
                                if dt_lo != 0.0 || dt_hi != 0.0 {
                                    nz = true;
                                    let ddb = dt_hi * pair.hi.inv_denom - dt_lo * pair.lo.inv_denom;
                                    self.gen_db_try[g][j] = self.gen_db[g][j] + ddb;
                                    self.rhs_cor[i][j + 2] += ddb * self.gen_step[g][j].inv;
                                } else {
                                    self.gen_db_try[g][j] = self.gen_db[g][j];
                                }
                            } else {
                                self.gen_db_try[g][j] = self.gen_db[g][j];
                            }
                        }
                    }
                    for e in 0..m {
                        if !self.lines[e][8].is_finite() { continue; }
                        let pair = &self.path.lines[e];
                        let dt0 = mcc_dt(pair[0].slack + ap_try * pair[0].ds, pair[0].z + ad_try * pair[0].dz, lo_box, dtau_lim);
                        let dt1 = mcc_dt(pair[1].slack + ap_try * pair[1].ds, pair[1].z + ad_try * pair[1].dz, lo_box, dtau_lim);
                        let base = self.tau_line[e];
                        self.tau_line_try[e] = [base[0] + dt0, base[1] + dt1];
                        if dt0 != 0.0 || dt1 != 0.0 {
                            nz = true;
                            let ts = self.thermal_step[e];
                            let dq0 = dt0 / ts.denom[0]; let dq1 = dt1 / ts.denom[1];
                            let db0 = (dq0 - ts.c[0] * ts.p[2] * dq1) * ts.inv_rho;
                            let db1 = (dq1 - ts.c[1] * ts.p[2] * dq0) * ts.inv_rho;
                            let [a, b] = self.ends[e];
                            self.rhs_cor[a][0] -= db0 * ts.jac[0][0] + db1 * ts.jac[1][0];
                            self.rhs_cor[a][1] -= db0 * ts.jac[0][1] + db1 * ts.jac[1][1];
                            self.rhs_cor[b][0] -= db0 * ts.jac[0][2] + db1 * ts.jac[1][2];
                            self.rhs_cor[b][1] -= db0 * ts.jac[0][3] + db1 * ts.jac[1][3];
                        }
                    }
                    if has_ang {
                        for e in 0..m {
                            let (row, pair) = &self.angles[e];
                            if pair.hi.slack > 0. {
                                let eps = Pair::angle_eps(row[0], row[1]);
                                let lo_a0 = lo_box.max(eps * pair.lo.z);
                                let lo_a1 = lo_box.max(eps * pair.hi.z);
                                let dt_lo = mcc_dt(pair.lo.slack + ap_try * pair.lo.ds, pair.lo.z + ad_try * pair.lo.dz, lo_a0, dtau_lim);
                                let dt_hi = mcc_dt(pair.hi.slack + ap_try * pair.hi.ds, pair.hi.z + ad_try * pair.hi.dz, lo_a1, dtau_lim);
                                let base = self.tau_ang[e];
                                self.tau_ang_try[e] = [base[0] + dt_lo, base[1] + dt_hi];
                                if dt_lo != 0.0 || dt_hi != 0.0 {
                                    nz = true;
                                    let db = dt_hi * pair.hi.inv_denom - dt_lo * pair.lo.inv_denom;
                                    let [a, b] = self.ends[e];
                                    self.rhs_cor[a][1] -= db; self.rhs_cor[b][1] += db;
                                }
                            }
                        }
                    }
                    nz
                };

                if any_nz {
                    if need_refine {
                        for i in 0..n {
                            for j in 0..4 { self.rhs_total[i][j] += self.rhs_cor[i][j]; }
                        }
                    }
                    self.plan.solve_with_factors(&mut self.rhs_cor);
                    let mut all_fin = true;
                    for i in 0..n {
                        for j in 0..4 {
                            let v = self.dx_cur[i][j] + self.rhs_cor[i][j];
                            if !v.is_finite() { all_fin = false; }
                            self.dx_try[i][j] = v;
                        }
                    }
                    if all_fin {
                        let mut mcc_ok = true;
                        if need_refine {
                            let mut dx_tmp = std::mem::take(&mut self.dx_try);
                            let rhs_tot = std::mem::take(&mut self.rhs_total);
                            let lin_res = self.plan.refine_solution(&mut dx_tmp, &rhs_tot, err);
                            self.dx_try = dx_tmp;
                            self.rhs_total = rhs_tot;
                            if !lin_res.is_finite() || (lin_res > 0.05 * err.max(tol)) {
                                mcc_ok = false;
                            }
                        }
                        if mcc_ok {
                            // Write dx_try's (ds, dz) directly into self.path.*: on the ~90% accepted
                            // case Pass 6 uses fast advance(step) with zero thermal_step recomputation;
                            // on the ~10% rejected case Pass 6 recomputes ds/dz for dx_cur.
                            let dx_try = std::mem::take(&mut self.dx_try);
                            let tb_try = std::mem::take(&mut self.tau_box_try);
                            let tg_try = std::mem::take(&mut self.tau_gen_try);
                            let tl_try = std::mem::take(&mut self.tau_line_try);
                            let ta_try = std::mem::take(&mut self.tau_ang_try);
                            let gdb_try = std::mem::take(&mut self.gen_db_try);
                            let step_try = self.eval_directions(
                                &dx_try, &tb_try, &tg_try, &tl_try, &ta_try, &gdb_try, 0.995,
                            );
                            self.dx_try = dx_try; self.tau_box_try = tb_try; self.tau_gen_try = tg_try;
                            self.tau_line_try = tl_try; self.tau_ang_try = ta_try; self.gen_db_try = gdb_try;
                            if step_try[0].min(step_try[1]) > alpha_min + 0.025 {
                                std::mem::swap(&mut self.dx_cur, &mut self.dx_try);
                                std::mem::swap(&mut self.tau_box, &mut self.tau_box_try);
                                std::mem::swap(&mut self.tau_gen, &mut self.tau_gen_try);
                                std::mem::swap(&mut self.tau_line, &mut self.tau_line_try);
                                std::mem::swap(&mut self.tau_ang, &mut self.tau_ang_try);
                                std::mem::swap(&mut self.gen_db, &mut self.gen_db_try);
                                step = step_try;
                            } else {
                                recompute_adv = true;
                            }
                        }
                    }
                }
            }
        }

        // 5. Physical primal step trust guard (cold path only; recovery uses pure monotone step)
        let mut max_dv = 0.0f64; let mut max_da = 0.0f64; let mut max_dx = 0.0f64;
        for r in &self.dx_cur {
            max_dv = max_dv.max(r[0].abs()); max_da = max_da.max(r[1].abs());
            max_dx = max_dx.max(r[0].abs().max(r[1].abs()));
        }
        if !RECOVERY {
            if step[0] * max_dv > 0.30 { step[0] = (0.30 / max_dv).min(step[0]); }
            if step[0] * max_da > 0.65 { step[0] = (0.65 / max_da).min(step[0]); }
        }

        // 6. Parallel Fused Advance (with proper else fallback & active-only complementarity count!)
        let dx = &self.dx_cur;
        let mut new_prod = 0.0f64;
        let mut new_cnt = 0usize;

        if let Some(pool) = pool_opt {
            let nw = nw_cfg.min(16);
            let mut partials = [(0.0f64, 0usize); 16];
            let p_ptr = partials.as_mut_ptr() as usize;
            let bus_ptr = bus.as_mut_ptr() as usize;
            let gen_ptr = gen.as_mut_ptr() as usize;
            let th_ptr = self.thermal_sorted.as_mut_ptr() as usize;
            let boxes_ptr = self.path.boxes.as_mut_ptr() as usize;
            let gens_ptr = self.path.generators.as_mut_ptr() as usize;
            let lines_p_ptr = self.path.lines.as_mut_ptr() as usize;
            let ang_ptr = self.angles.as_mut_ptr() as usize;
            let box_step = &self.box_step;
            let gen_bus = &self.gen_bus;
            let gen_step = &self.gen_step;
            let gen_db = &self.gen_db;
            let has_rate = &self.line_has_rate;
            let all_rated = self.all_lines_rated;
            let ends = &self.ends;
            let thermal_step = &self.thermal_step;
            let tau_box = &self.tau_box;
            let tau_gen = &self.tau_gen;
            let tau_line = &self.tau_line;
            let tau_ang = &self.tau_ang;
            pool.run(nw, |tid, n_w| {
                let mut pr = 0.0f64;
                let mut cnt = 0usize;
                let i0 = n * tid / n_w; let i1 = n * (tid + 1) / n_w;
                let g0 = ng * tid / n_w; let g1 = ng * (tid + 1) / n_w;
                let e0 = m * tid / n_w; let e1 = m * (tid + 1) / n_w;
                let a0 = na * tid / n_w; let a1 = na * (tid + 1) / n_w;

                let bus_sl = unsafe { slice::from_raw_parts_mut((bus_ptr as *mut [f64; 6]).add(i0), i1 - i0) };
                let boxes_sl = unsafe { slice::from_raw_parts_mut((boxes_ptr as *mut [Pair; 2]).add(i0), i1 - i0) };
                let gen_sl = unsafe { slice::from_raw_parts_mut((gen_ptr as *mut V).add(g0), g1 - g0) };
                let gens_sl = unsafe { slice::from_raw_parts_mut((gens_ptr as *mut [Pair; 2]).add(g0), g1 - g0) };
                let th_sl = unsafe { slice::from_raw_parts_mut((th_ptr as *mut [f64; 2]).add(e0), e1 - e0) };
                let lp_sl = unsafe { slice::from_raw_parts_mut((lines_p_ptr as *mut [Interior; 2]).add(e0), e1 - e0) };

                if recompute_adv {
                    if na > 0 {
                        let ang_sl = unsafe { slice::from_raw_parts_mut((ang_ptr as *mut ([f64; 3], Pair)).add(a0), a1 - a0) };
                        for (off, (row, pair)) in ang_sl.iter_mut().enumerate() {
                            let e = a0 + off;
                            if pair.hi.slack > 0. {
                                let [a, b] = ends[e];
                                let d = dx[a][1] - dx[b][1];
                                let (ds_lo, dz_lo) = pair.lo.eval_dir(-d, tau_ang[e][0]);
                                let (ds_hi, dz_hi) = pair.hi.eval_dir(d, tau_ang[e][1]);
                                row[2] = pair.hi.advance_with(ds_hi, dz_hi, step) - pair.lo.advance_with(ds_lo, dz_lo, step);
                                let eps = Pair::angle_eps(row[0], row[1]);
                                pr += pair.lo.z * (pair.lo.slack - eps).max(0.) + pair.hi.z * (pair.hi.slack - eps).max(0.);
                                cnt += 2;
                            } else { row[2] = 0.0; }
                        }
                    }
                    for off in 0..(i1 - i0) {
                        let i = i0 + off;
                        let x = &mut bus_sl[off];
                        let pairs = &mut boxes_sl[off];
                        for j in 0..2 {
                            let d = dx[i][j];
                            x[j] += step[0] * d;
                            x[j + 2] += step[1] * dx[i][j + 2];
                            let pair = &mut pairs[j];
                            if pair.hi.slack > 0. {
                                let (ds_lo, dz_lo) = pair.lo.eval_dir(-d, tau_box[i][j][0]);
                                let (ds_hi, dz_hi) = pair.hi.eval_dir(d, tau_box[i][j][1]);
                                x[j + 4] = pair.hi.advance_with(ds_hi, dz_hi, step) - pair.lo.advance_with(ds_lo, dz_lo, step);
                                pr += pair.lo.z * pair.lo.slack + pair.hi.z * pair.hi.slack;
                                cnt += 2;
                            } else {
                                x[j + 4] += step[1] * (box_step[i][j].at(d) - x[j + 4]);
                            }
                        }
                    }
                    for off in 0..(g1 - g0) {
                        let g = g0 + off;
                        let i = gen_bus[g] as usize;
                        let x = &mut gen_sl[off];
                        let pairs = &mut gens_sl[off];
                        for j in 0..2 {
                            let s = gen_step[g][j];
                            let delta = (s.r - s.inv * gen_db[g][j]) - s.inv * dx[i][2 + j];
                            x[j] += step[0] * delta;
                            let pair = &mut pairs[j];
                            if pair.hi.slack > 0. {
                                let (ds_lo, dz_lo) = pair.lo.eval_dir(-delta, tau_gen[g][j][0]);
                                let (ds_hi, dz_hi) = pair.hi.eval_dir(delta, tau_gen[g][j][1]);
                                x[j + 2] = pair.hi.advance_with(ds_hi, dz_hi, step) - pair.lo.advance_with(ds_lo, dz_lo, step);
                                pr += pair.lo.z * pair.lo.slack + pair.hi.z * pair.hi.slack;
                                cnt += 2;
                            } else {
                                x[j + 2] += step[1] * (s.bound.at(delta) - x[j + 2]);
                            }
                        }
                    }
                    for off in 0..(e1 - e0) {
                        let e = e0 + off;
                        if !all_rated && has_rate[e] == 0 { continue; }
                        let [a, b] = ends[e];
                        let dx_ab = [dx[a][0], dx[a][1], dx[b][0], dx[b][1]];
                        let ts = thermal_step[e];
                        let jdx0 = dot4(ts.jac[0], dx_ab);
                        let jdx1 = dot4(ts.jac[1], dx_ab);
                        let pair = &mut lp_sl[off];
                        let q0 = (tau_line[e][0] - pair[0].z * (pair[0].margin - jdx0)) / ts.denom[0];
                        let q1 = (tau_line[e][1] - pair[1].z * (pair[1].margin - jdx1)) / ts.denom[1];
                        let dz0 = (q0 - ts.c[0] * ts.p[2] * q1) * ts.inv_rho;
                        let dz1 = (q1 - ts.c[1] * ts.p[2] * q0) * ts.inv_rho;
                        let ds0 = pair[0].margin - jdx0 - pair[0].slack + ts.p[0] * dz0 + ts.p[2] * dz1;
                        let ds1 = pair[1].margin - jdx1 - pair[1].slack + ts.p[2] * dz0 + ts.p[1] * dz1;
                        th_sl[off][0] = pair[0].advance_with(ds0, dz0, step);
                        th_sl[off][1] = pair[1].advance_with(ds1, dz1, step);
                        pr += pair[0].z * pair[0].slack + pair[1].z * pair[1].slack;
                        cnt += 2;
                    }
                } else {
                    if na > 0 {
                        let ang_sl = unsafe { slice::from_raw_parts_mut((ang_ptr as *mut ([f64; 3], Pair)).add(a0), a1 - a0) };
                        for (row, pair) in ang_sl.iter_mut() {
                            if pair.hi.slack > 0. {
                                row[2] = pair.hi.advance(step) - pair.lo.advance(step);
                                let eps = Pair::angle_eps(row[0], row[1]);
                                pr += pair.lo.z * (pair.lo.slack - eps).max(0.) + pair.hi.z * (pair.hi.slack - eps).max(0.);
                                cnt += 2;
                            } else {
                                row[2] = 0.0;
                            }
                        }
                    }
                    for off in 0..(i1 - i0) {
                        let i = i0 + off;
                        let x = &mut bus_sl[off];
                        let pairs = &mut boxes_sl[off];
                        for j in 0..2 {
                            x[j] += step[0] * dx[i][j];
                            x[j + 2] += step[1] * dx[i][j + 2];
                            let pair = &mut pairs[j];
                            if pair.hi.slack > 0. {
                                x[j + 4] = pair.hi.advance(step) - pair.lo.advance(step);
                                pr += pair.lo.z * pair.lo.slack + pair.hi.z * pair.hi.slack;
                                cnt += 2;
                            } else {
                                let proposed = box_step[i][j].at(dx[i][j]);
                                x[j + 4] += step[1] * (proposed - x[j + 4]);
                            }
                        }
                    }
                    for off in 0..(g1 - g0) {
                        let g = g0 + off;
                        let i = gen_bus[g] as usize;
                        let x = &mut gen_sl[off];
                        let pairs = &mut gens_sl[off];
                        for j in 0..2 {
                            let s = gen_step[g][j];
                            let delta = if RECOVERY {
                                s.r - s.inv * dx[i][2 + j]
                            } else {
                                (s.r - s.inv * gen_db[g][j]) - s.inv * dx[i][2 + j]
                            };
                            x[j] += step[0] * delta;
                            let pair = &mut pairs[j];
                            if pair.hi.slack > 0. {
                                x[j + 2] = pair.hi.advance(step) - pair.lo.advance(step);
                                pr += pair.lo.z * pair.lo.slack + pair.hi.z * pair.hi.slack;
                                cnt += 2;
                            } else {
                                x[j + 2] += step[1] * (s.bound.at(delta) - x[j + 2]);
                            }
                        }
                    }
                    for off in 0..(e1 - e0) {
                        let e = e0 + off;
                        if !all_rated && has_rate[e] == 0 { continue; }
                        let pair = &mut lp_sl[off];
                        th_sl[off][0] = pair[0].advance(step);
                        th_sl[off][1] = pair[1].advance(step);
                        pr += pair[0].z * pair[0].slack + pair[1].z * pair[1].slack;
                        cnt += 2;
                    }
                }
                unsafe { *(p_ptr as *mut (f64, usize)).add(tid) = (pr, cnt); }
            });
            for t in 0..nw { new_prod += partials[t].0; new_cnt += partials[t].1; }
        } else if recompute_adv {
            let path = &mut self.path;
            for (e, (row, pair)) in self.angles.iter_mut().enumerate() {
                if pair.hi.slack > 0. {
                    let [a, b] = self.ends[e];
                    let d = dx[a][1] - dx[b][1];
                    let (ds_lo, dz_lo) = pair.lo.eval_dir(-d, self.tau_ang[e][0]);
                    let (ds_hi, dz_hi) = pair.hi.eval_dir(d, self.tau_ang[e][1]);
                    row[2] = pair.hi.advance_with(ds_hi, dz_hi, step) - pair.lo.advance_with(ds_lo, dz_lo, step);
                    let eps = Pair::angle_eps(row[0], row[1]);
                    new_prod += pair.lo.z * (pair.lo.slack - eps).max(0.) + pair.hi.z * (pair.hi.slack - eps).max(0.);
                    new_cnt += 2;
                } else {
                    row[2] = 0.0;
                }
            }
            for (i, x) in bus.iter_mut().enumerate() {
                for j in 0..2 {
                    let d = dx[i][j];
                    x[j] += step[0] * d;
                    x[j + 2] += step[1] * dx[i][j + 2];
                    let pair = &mut path.boxes[i][j];
                    if pair.hi.slack > 0. {
                        let (ds_lo, dz_lo) = pair.lo.eval_dir(-d, self.tau_box[i][j][0]);
                        let (ds_hi, dz_hi) = pair.hi.eval_dir(d, self.tau_box[i][j][1]);
                        x[j + 4] = pair.hi.advance_with(ds_hi, dz_hi, step) - pair.lo.advance_with(ds_lo, dz_lo, step);
                        new_prod += pair.lo.z * pair.lo.slack + pair.hi.z * pair.hi.slack;
                        new_cnt += 2;
                    } else {
                        let proposed = self.box_step[i][j].at(d);
                        x[j + 4] += step[1] * (proposed - x[j + 4]);
                    }
                }
            }
            for (g, x) in gen.iter_mut().enumerate() {
                let i = self.gen[g][0] as usize;
                for j in 0..2 {
                    let s = self.gen_step[g][j];
                    let delta = (s.r - s.inv * self.gen_db[g][j]) - s.inv * dx[i][2 + j];
                    x[j] += step[0] * delta;
                    let pair = &mut path.generators[g][j];
                    if pair.hi.slack > 0. {
                        let (ds_lo, dz_lo) = pair.lo.eval_dir(-delta, self.tau_gen[g][j][0]);
                        let (ds_hi, dz_hi) = pair.hi.eval_dir(delta, self.tau_gen[g][j][1]);
                        x[j + 2] = pair.hi.advance_with(ds_hi, dz_hi, step) - pair.lo.advance_with(ds_lo, dz_lo, step);
                        new_prod += pair.lo.z * pair.lo.slack + pair.hi.z * pair.hi.slack;
                        new_cnt += 2;
                    } else {
                        x[j + 2] += step[1] * (s.bound.at(delta) - x[j + 2]);
                    }
                }
            }
            for (e, mu_e) in self.thermal_sorted.iter_mut().enumerate() {
                if !self.lines[e][8].is_finite() { continue; }
                let [a, b] = self.ends[e];
                let dx_ab = [dx[a][0], dx[a][1], dx[b][0], dx[b][1]];
                let ts = self.thermal_step[e];
                let jdx0 = dot4(ts.jac[0], dx_ab);
                let jdx1 = dot4(ts.jac[1], dx_ab);
                let pair = &mut path.lines[e];
                let q0 = (self.tau_line[e][0] - pair[0].z * (pair[0].margin - jdx0)) / ts.denom[0];
                let q1 = (self.tau_line[e][1] - pair[1].z * (pair[1].margin - jdx1)) / ts.denom[1];
                let dz0 = (q0 - ts.c[0] * ts.p[2] * q1) * ts.inv_rho;
                let dz1 = (q1 - ts.c[1] * ts.p[2] * q0) * ts.inv_rho;
                let ds0 = pair[0].margin - jdx0 - pair[0].slack + ts.p[0] * dz0 + ts.p[2] * dz1;
                let ds1 = pair[1].margin - jdx1 - pair[1].slack + ts.p[2] * dz0 + ts.p[1] * dz1;
                mu_e[0] = pair[0].advance_with(ds0, dz0, step);
                mu_e[1] = pair[1].advance_with(ds1, dz1, step);
                new_prod += pair[0].z * pair[0].slack + pair[1].z * pair[1].slack;
                new_cnt += 2;
            }
        } else {
            let path = &mut self.path;
            for (row, pair) in &mut self.angles {
                if pair.hi.slack > 0. {
                    row[2] = pair.hi.advance(step) - pair.lo.advance(step);
                    let eps = Pair::angle_eps(row[0], row[1]);
                    new_prod += pair.lo.z * (pair.lo.slack - eps).max(0.) + pair.hi.z * (pair.hi.slack - eps).max(0.);
                    new_cnt += 2;
                } else {
                    row[2] = 0.0;
                }
            }
            for (i, x) in bus.iter_mut().enumerate() {
                for j in 0..2 {
                    x[j] += step[0] * dx[i][j];
                    x[j + 2] += step[1] * dx[i][j + 2];
                    let pair = &mut path.boxes[i][j];
                    if pair.hi.slack > 0. {
                        x[j + 4] = pair.hi.advance(step) - pair.lo.advance(step);
                        new_prod += pair.lo.z * pair.lo.slack + pair.hi.z * pair.hi.slack;
                        new_cnt += 2;
                    } else {
                        let proposed = self.box_step[i][j].at(dx[i][j]);
                        x[j + 4] += step[1] * (proposed - x[j + 4]);
                    }
                }
            }
            for (g, x) in gen.iter_mut().enumerate() {
                let i = self.gen[g][0] as usize;
                for j in 0..2 {
                    let s = self.gen_step[g][j];
                    let delta = if RECOVERY {
                        s.r - s.inv * dx[i][2 + j]
                    } else {
                        (s.r - s.inv * self.gen_db[g][j]) - s.inv * dx[i][2 + j]
                    };
                    x[j] += step[0] * delta;
                    let pair = &mut path.generators[g][j];
                    if pair.hi.slack > 0. {
                        x[j + 2] = pair.hi.advance(step) - pair.lo.advance(step);
                        new_prod += pair.lo.z * pair.lo.slack + pair.hi.z * pair.hi.slack;
                        new_cnt += 2;
                    } else {
                        x[j + 2] += step[1] * (s.bound.at(delta) - x[j + 2]);
                    }
                }
            }
            for (e, mu_e) in self.thermal_sorted.iter_mut().enumerate() {
                if !self.lines[e][8].is_finite() { continue; }
                for j in 0..2 {
                    let s = &mut path.lines[e][j];
                    mu_e[j] = s.advance(step);
                    new_prod += s.z * s.slack;
                    new_cnt += 1;
                }
            }
        }
        // Restore v8's 3x RECOVERY centering (0.45 * mu vs 0.15 * mu) for monotone central-path stability,
        // and gate target collapse in RECOVERY while power-balance / stationarity residual remains large.
        let old_target = self.path.target;
        let center_mult = if RECOVERY { 0.45 } else { 0.15 };
        self.path.target = (center_mult * new_prod / (new_cnt.max(1) as f64)).max(1e-13);
        if RECOVERY && res > 1e-3 && res > 10.0 * old_target {
            self.path.target = self.path.target.max(old_target);
        }
        self.path.push = 0.;
        Some((step[0].min(step[1]), max_dx, false))
    }

    fn scaled_cost_delta(&self, gen_a: &[V], gen_b: &[V]) -> f64 {
        let mut delta = 0.0f64;
        for g in 0..self.gen.len() {
            let pa = gen_a[g][0];
            let pb = gen_b[g][0];
            let c2 = self.gen[g][5];
            let c1 = self.gen[g][6];
            delta += (pb - pa) * (c1 + c2 * (pa + pb));
        }
        delta
    }

    fn run_ipm_loop<const RECOVERY: bool>(
        &mut self,
        load: &[[f64; 2]],
        bus: &mut [[f64; 6]],
        gen: &mut [V],
        steps: usize,
        damping: f64,
        tol: f64,
        push: f64,
        trace: &mut [f64],
    ) -> i32 {
        let n = self.buses.len();
        self.path.push = push;
        self.path.target = push * push;
        let mut reg = damping;
        let mut last_reg = 0.;
        let mut thermal_cap = THERMAL_HESS_CAP;
        let mut last_alpha = 0.0f64;

        let prof = std::env::var_os("OPF_PROFILE").is_some();
        let mut t_assem = 0.0f64;
        let mut t_fac = 0.0f64;
        let mut t_meh = 0.0f64;
        let mut total_shifts = 0usize;
        let mut iters_done = 0usize;
        let mut inertia_active = RECOVERY;
        let mut inertia_age = 0usize;
        let mut err_hist: Vec<f64> = Vec::with_capacity(steps + 1);
        let mut stall_streak = 0usize;
        let mut was_retry = false;

        for k in 0..=steps {
            let target_rhs = if RECOVERY { self.path.target.max(1e-13) } else { 0.0 };
            let ts0 = if prof { Some(std::time::Instant::now()) } else { None };
            let (err, angle_viol, res) = self.assemble_affine(bus, gen, load, reg, thermal_cap, target_rhs);
            if let Some(t) = ts0 { t_assem += t.elapsed().as_secs_f64() * 1000.0; }
            trace[k] = err;
            if !err.is_finite() || !angle_viol.is_finite() || !res.is_finite() {
                if prof {
                    eprintln!(
                        "PROF NAN n={} nt={} it={} err={:.2e} angv={:.2e} assem={:.1}ms fac={:.1}ms meh={:.1}ms shifts={}",
                        n, self.plan.n_threads, iters_done, err, angle_viol, t_assem, t_fac, t_meh, total_shifts
                    );
                }
                return -(k as i32) - 1;
            }
            if !was_retry {
                err_hist.push(err);
            }
            if err < tol && angle_viol == 0.0 {
                if prof {
                    eprintln!(
                        "PROF n={} nt={} it={} assem={:.1}ms fac={:.1}ms meh={:.1}ms shifts={} sn={} sub={} trunk={} blks={} par_bck={}",
                        n, self.plan.n_threads, iters_done, t_assem, t_fac, t_meh, total_shifts,
                        self.plan.supernodes.len(), self.plan.subtrees.len(), self.plan.trunk_sns.len(),
                        self.plan.blocks.len(), self.plan.use_par_bck
                    );
                }
                return k as i32;
            }
            if k == steps || err > 1e8 {
                if prof {
                    eprintln!(
                        "PROF FAIL n={} nt={} it={} err={:.2e} assem={:.1}ms fac={:.1}ms meh={:.1}ms shifts={}",
                        n, self.plan.n_threads, iters_done, err, t_assem, t_fac, t_meh, total_shifts
                    );
                }
                return -(k as i32) - 1;
            }

            // Adaptive lazy local inertia control (windowed saddle detector):
            // Start cold with pure unperturbed Newton-Mehrotra (optimal on API & normal grids).
            // Engage local pivot inertia only if truly stalled over a sliding window
            // (never fooled by iter-1 transients) or on an extreme >200x iter-1 blowup, and
            // release to exact unperturbed Newton polish once inside the local basin (err <= 1e-2).
            // If cold remains completely flat for 40 straight iterations after inertia engaged,
            // hand off early to monotone recovery instead of burning dead iterations.
            if !RECOVERY && !was_retry {
                let eh_len = err_hist.len();
                if !inertia_active {
                    if eh_len >= 2 && eh_len <= 4 && err > 200.0 * err_hist[0] {
                        inertia_active = true;
                        inertia_age = 0;
                        stall_streak = 0;
                    } else if eh_len >= 15 {
                        if err > 0.65 * err_hist[eh_len - 15] {
                            stall_streak += 1;
                            if stall_streak >= 7 {
                                inertia_active = true;
                                inertia_age = 0;
                                stall_streak = 0;
                            }
                        } else {
                            stall_streak = 0;
                        }
                    }
                } else {
                    inertia_age += 1;
                    if err <= 1e-2 && (last_alpha >= 0.20 || inertia_age >= 20) {
                        inertia_active = false;
                        inertia_age = 0;
                        stall_streak = 0;
                    } else if inertia_age >= 50 && eh_len >= 91 && err > 0.85 * err_hist[eh_len - 41] {
                        if prof {
                            eprintln!(
                                "PROF EARLY-HANDOFF n={} nt={} it={} err={:.2e} assem={:.1}ms fac={:.1}ms meh={:.1}ms shifts={}",
                                n, self.plan.n_threads, iters_done, err, t_assem, t_fac, t_meh, total_shifts
                            );
                        }
                        return -(k as i32) - 1;
                    }
                }
            }
            was_retry = false;
            let use_local_inertia = inertia_active;
            let check_res = thermal_cap < THERMAL_HESS_CAP;
            let ts1 = if prof { Some(std::time::Instant::now()) } else { None };
            let ok_fac = if use_local_inertia {
                self.plan.factor_and_solve_affine::<1>(check_res)
            } else {
                self.plan.factor_and_solve_affine::<0>(check_res)
            };
            if let Some(t) = ts1 { t_fac += t.elapsed().as_secs_f64() * 1000.0; }
            total_shifts += self.plan.local_shifts;
            if ok_fac.is_none() || !self.plan.rhs.iter().flatten().all(|v| v.is_finite()) {
                if thermal_cap > 1e5 { thermal_cap = (thermal_cap * 0.1).max(1e5); was_retry = true; continue; }
                return -(k as i32) - 1;
            }
            if RECOVERY && self.plan.negative != 2 * n {
                reg = if reg == damping { if last_reg == 0. { 1e-4 } else { last_reg * 2. } } else { reg * 10. };
                if reg > 1e7 { return -(k as i32) - 1; }
                was_retry = true;
                continue;
            }
            let ts2 = if prof { Some(std::time::Instant::now()) } else { None };
            let Some((alpha, max_dx, backoff)) = self.mehrotra_mcc_step::<RECOVERY>(bus, gen, err, res, tol, check_res, last_alpha) else {
                if thermal_cap > 1e5 { thermal_cap = (thermal_cap * 0.1).max(1e5); was_retry = true; continue; }
                return -(k as i32) - 1;
            };
            if let Some(t) = ts2 { t_meh += t.elapsed().as_secs_f64() * 1000.0; }
            iters_done += 1;
            if backoff {
                if thermal_cap > 1e5 { thermal_cap = (thermal_cap * 0.1).max(1e5); was_retry = true; continue; }
                return -(k as i32) - 1;
            }
            last_alpha = alpha;
            if RECOVERY {
                if reg > damping { last_reg = reg; }
                reg = (reg * 0.25).max(damping);
            }
            if alpha < 0.05 && max_dx > 5. * err {
                reg = (reg * 4.).min(1e-3);
            } else if alpha > 0.2 {
                reg = (reg * 0.25).max(damping);
            }
        }
        unreachable!()
    }
}

// ============================================================================
// C FFI Exports (null-checked, index-checked, panic-isolated)
// ============================================================================
#[no_mangle]
pub unsafe extern "C" fn order(n: usize, m: usize, edges: *const [usize; 2], out: *mut usize) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if n == 0 || out.is_null() { return; }
        let out_sl = slice::from_raw_parts_mut(out, n);
        if m > 0 && edges.is_null() {
            for i in 0..n { out_sl[i] = i; }
            return;
        }
        let edge_sl = if m == 0 { &[] } else { slice::from_raw_parts(edges, m) };
        if edge_sl.iter().any(|&[a, b]| a >= n || b >= n) {
            for i in 0..n { out_sl[i] = i; }
            return;
        }
        let rank = fast_min_fill_and_postorder(n, edge_sl);
        out_sl.copy_from_slice(&rank);
    }));
}

fn count_connected_components(n: usize, edges: &[[usize; 2]]) -> usize {
    if n == 0 { return 0; }
    let mut parent: Vec<usize> = (0..n).collect();
    let mut rank = vec![0u8; n];
    let mut comps = n;
    for &[a, b] in edges {
        if a >= n || b >= n { return usize::MAX; }
        let mut ra = a;
        while parent[ra] != ra {
            parent[ra] = parent[parent[ra]];
            ra = parent[ra];
        }
        let mut rb = b;
        while parent[rb] != rb {
            parent[rb] = parent[parent[rb]];
            rb = parent[rb];
        }
        if ra != rb {
            if rank[ra] < rank[rb] {
                parent[ra] = rb;
            } else if rank[ra] > rank[rb] {
                parent[rb] = ra;
            } else {
                parent[rb] = ra;
                rank[ra] += 1;
            }
            comps -= 1;
        }
    }
    comps
}

#[no_mangle]
pub unsafe extern "C" fn connected_components(
    n: usize,
    m: usize,
    edges: *const [usize; 2],
) -> usize {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if m > 0 && edges.is_null() { return usize::MAX; }
        let edge_slice = if m == 0 { &[] } else { slice::from_raw_parts(edges, m) };
        count_connected_components(n, edge_slice)
    })).unwrap_or(usize::MAX)
}

// Independently implemented in Rust (no source copied), following the sparse symbolic/numeric LDL^T formulation of
// Tim Davis, "Algorithm 849: A Concise Sparse Cholesky Factorization Package", ACM TOMS 31(4), 2005,
// and "Direct Methods for Sparse Linear Systems", SIAM, 2006.
fn solve_laplacian_2rhs_standalone(
    n: usize,
    raw_edges: &[[usize; 2]],
    weights: &[f64],
    log_tap: &[f64],
    shift_rad: &[f64],
    slack: usize,
    vm_out: &mut [f64],
    va_out: &mut [f64],
) -> i32 {
    let m = raw_edges.len();
    if n == 0
        || slack >= n
        || weights.len() != m
        || log_tap.len() != m
        || shift_rad.len() != m
        || vm_out.len() != n
        || va_out.len() != n
    {
        return -1;
    }
    let mut max_w = 0.0f64;
    for e in 0..m {
        let [a, b] = raw_edges[e];
        let w = weights[e];
        if a >= n || b >= n || !(w >= 0.0 && w.is_finite()) || !log_tap[e].is_finite() || !shift_rad[e].is_finite() {
            return -1;
        }
        if w > max_w { max_w = w; }
    }
    // Scale down extreme branch weights so (L_w + I) stays strictly SPD in float64.
    let w_scale = if max_w > 1e10 { 1e10 / max_w } else { 1.0 };

    let rank = fast_min_fill_and_postorder(n, raw_edges);
    let mut diag = vec![1.0f64; n];
    let mut rhs0 = vec![0.0f64; n];
    let mut rhs1 = vec![0.0f64; n];
    let mut upper_cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for e in 0..m {
        let [oa, ob] = raw_edges[e];
        let a = rank[oa];
        let b = rank[ob];
        let w = weights[e] * w_scale;
        let w0 = w * log_tap[e];
        let w1 = w * shift_rad[e];
        rhs0[a] += w0;
        rhs0[b] -= w0;
        rhs1[a] += w1;
        rhs1[b] -= w1;
        if a != b {
            diag[a] += w;
            diag[b] += w;
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            upper_cols[hi].push((lo, -w));
        }
    }
    for col in &mut upper_cols {
        if col.len() > 1 {
            col.sort_unstable_by_key(|&(row, _)| row);
            let mut w_idx = 0usize;
            for r_idx in 1..col.len() {
                if col[r_idx].0 == col[w_idx].0 {
                    col[w_idx].1 += col[r_idx].1;
                } else {
                    w_idx += 1;
                    col[w_idx] = col[r_idx];
                }
            }
            col.truncate(w_idx + 1);
        }
    }

    const NONE: usize = usize::MAX;
    let mut parent = vec![NONE; n];
    let mut lnz = vec![0usize; n];
    let mut flag = vec![NONE; n];
    for k in 0..n {
        flag[k] = k;
        for &(row, _) in &upper_cols[k] {
            let mut c = row;
            while flag[c] != k {
                if parent[c] == NONE {
                    parent[c] = k;
                }
                lnz[c] += 1;
                flag[c] = k;
                c = parent[c];
                if c == NONE {
                    break;
                }
            }
        }
    }

    let mut lp = vec![0usize; n + 1];
    for k in 0..n {
        lp[k + 1] = lp[k] + lnz[k];
    }
    let nnz_l = lp[n];
    let mut li = vec![0usize; nnz_l];
    let mut lx = vec![0.0f64; nnz_l];
    let mut next_pos = lp[..n].to_vec();
    let mut d_val = vec![0.0f64; n];
    let mut y = vec![0.0f64; n];
    let mut pattern = vec![0usize; n];
    let mut branch = Vec::new();
    flag.fill(NONE);

    for k in 0..n {
        y[k] = 0.0;
        flag[k] = k;
        let mut top = n;
        for &(row, val) in &upper_cols[k] {
            y[row] += val;
            branch.clear();
            let mut c = row;
            while flag[c] != k {
                branch.push(c);
                flag[c] = k;
                c = parent[c];
                if c == NONE {
                    break;
                }
            }
            let len = branch.len();
            if len > 0 {
                top -= len;
                pattern[top..top + len].copy_from_slice(&branch);
            }
        }
        let mut dk = diag[k];
        for &i in &pattern[top..n] {
            let yi = y[i];
            y[i] = 0.0;
            let p_start = lp[i];
            let p_end = next_pos[i];
            for q in p_start..p_end {
                y[li[q]] -= lx[q] * yi;
            }
            let l_ki = yi / d_val[i];
            dk -= l_ki * yi;
            li[p_end] = k;
            lx[p_end] = l_ki;
            next_pos[i] = p_end + 1;
        }
        if !(dk > 0.0 && dk.is_finite()) {
            return -1;
        }
        d_val[k] = dk;
    }

    for k in 0..n {
        let y0 = rhs0[k];
        let y1 = rhs1[k];
        for p in lp[k]..lp[k + 1] {
            let r = li[p];
            let l = lx[p];
            rhs0[r] -= l * y0;
            rhs1[r] -= l * y1;
        }
    }
    for k in 0..n {
        let inv_d = d_val[k].recip();
        rhs0[k] *= inv_d;
        rhs1[k] *= inv_d;
    }
    for k in (0..n).rev() {
        let mut x0 = rhs0[k];
        let mut x1 = rhs1[k];
        for p in lp[k]..lp[k + 1] {
            let r = li[p];
            let l = lx[p];
            x0 -= l * rhs0[r];
            x1 -= l * rhs1[r];
        }
        rhs0[k] = x0;
        rhs1[k] = x1;
    }

    let va_slack = rhs1[rank[slack]];
    if !va_slack.is_finite() {
        return -1;
    }
    for orig in 0..n {
        let rk = rank[orig];
        let vm_i = rhs0[rk].exp();
        let va_i = rhs1[rk] - va_slack;
        if !(vm_i > 0.0 && vm_i.is_finite() && va_i.is_finite()) {
            return -1;
        }
        vm_out[orig] = vm_i;
        va_out[orig] = va_i;
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn transformer_start_standalone(
    n: usize,
    m: usize,
    edges: *const [usize; 2],
    weights: *const f64,
    log_tap: *const f64,
    shift_rad: *const f64,
    slack: usize,
    vm_out: *mut f64,
    va_out: *mut f64,
) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if n == 0 || vm_out.is_null() || va_out.is_null() {
            return -1;
        }
        if m > 0 && (edges.is_null() || weights.is_null() || log_tap.is_null() || shift_rad.is_null()) {
            return -1;
        }
        let edge_slice = if m == 0 { &[] } else { slice::from_raw_parts(edges, m) };
        let w_slice = if m == 0 { &[] } else { slice::from_raw_parts(weights, m) };
        let lt_slice = if m == 0 { &[] } else { slice::from_raw_parts(log_tap, m) };
        let sh_slice = if m == 0 { &[] } else { slice::from_raw_parts(shift_rad, m) };
        let vm = slice::from_raw_parts_mut(vm_out, n);
        let va = slice::from_raw_parts_mut(va_out, n);
        solve_laplacian_2rhs_standalone(n, edge_slice, w_slice, lt_slice, sh_slice, slack, vm, va)
    })).unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn create(
    n: usize,
    m: usize,
    g: usize,
    ends_in: *const [usize; 2],
    buses: *const [f64; 6],
    lines_in: *const [f64; 9],
    gen: *const [f64; 7],
) -> *mut Grid {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if n == 0 || m == 0 || g == 0 {
            return std::ptr::null_mut();
        }
        if n > u32::MAX as usize || m > (u32::MAX as usize / 2) || g > u32::MAX as usize {
            return std::ptr::null_mut();
        }
        if ends_in.is_null() || buses.is_null() || lines_in.is_null() || gen.is_null() {
            return std::ptr::null_mut();
        }
        let raw_ends = slice::from_raw_parts(ends_in, m);
        let raw_buses = slice::from_raw_parts(buses, n);
        let raw_lines = slice::from_raw_parts(lines_in, m);
        let raw_gen = slice::from_raw_parts(gen, g);

        for &[a, b] in raw_ends {
            if a >= n || b >= n || a == b {
                return std::ptr::null_mut();
            }
        }
        for b in raw_buses {
            if !b[0].is_finite() || !b[1].is_finite() || !b[2].is_finite() || !b[3].is_finite()
                || b[2] > b[3] || b[4].is_nan() || b[5].is_nan() || b[4] > b[5]
            {
                return std::ptr::null_mut();
            }
        }
        for l in raw_lines {
            if !l[0..8].iter().all(|v| v.is_finite()) || l[8].is_nan() {
                return std::ptr::null_mut();
            }
        }
        for row in raw_gen {
            if !row.iter().all(|v| v.is_finite()) {
                return std::ptr::null_mut();
            }
            if row[0] < 0.0 || row[0] >= n as f64 || (row[0] as usize) >= n {
                return std::ptr::null_mut();
            }
            if row[1] > row[2] || row[3] > row[4] || row[5] < 0.0 {
                return std::ptr::null_mut();
            }
        }

        let mut perm: Vec<usize> = (0..m).collect();
        perm.sort_unstable_by_key(|&e| {
            let [a, b] = raw_ends[e];
            (a.min(b), a.max(b), e)
        });
        let ends: Vec<[usize; 2]> = perm.iter().map(|&e| raw_ends[e]).collect();
        let lines: Vec<[f64; 9]> = perm.iter().map(|&e| raw_lines[e]).collect();
        let gen_vec = raw_gen.to_vec();

        let plan = Plan::new(n, &ends);
        let nw = plan.n_threads;
        let mut par_edge_splits = Vec::new();
        let mut par_orig_splits = Vec::new();
        if nw > 1 && m >= 10_000 {
            par_edge_splits.push(0usize);
            for t in 1..nw {
                let mut idx = m * t / nw;
                while idx < m && idx > 0 && plan.branch_orig[idx] == plan.branch_orig[idx - 1] {
                    idx += 1;
                }
                if idx > *par_edge_splits.last().unwrap() && idx < m {
                    par_edge_splits.push(idx);
                }
            }
            par_edge_splits.push(m);
            for t in 0..(par_edge_splits.len() - 1) {
                let s = par_edge_splits[t];
                let e_end = par_edge_splits[t + 1];
                let os = plan.branch_orig[s] as usize;
                let oe = plan.branch_orig[e_end - 1] as usize + 1;
                par_orig_splits.push((os, oe));
            }
            let mut ok_splits = par_orig_splits.first().map(|&(os, _)| os == 0).unwrap_or(false)
                && par_orig_splits.last().map(|&(_, oe)| oe == plan.orig_u.len()).unwrap_or(false);
            if ok_splits {
                for w in par_orig_splits.windows(2) {
                    if w[0].1 != w[1].0 { ok_splits = false; break; }
                }
            }
            if !ok_splits {
                par_edge_splits.clear();
                par_orig_splits.clear();
            }
        }

        // Per-bus CSR over sorted branches (preserving ascending branch order per bus).
        let mut bus_edge_cnt = vec![0u32; n];
        for &[a, b] in &ends {
            bus_edge_cnt[a] += 1;
            bus_edge_cnt[b] += 1;
        }
        let mut bus_edge_ptr = vec![0u32; n + 1];
        for i in 0..n {
            bus_edge_ptr[i + 1] = bus_edge_ptr[i] + bus_edge_cnt[i];
        }
        let mut bus_edge_idx = vec![0u32; bus_edge_ptr[n] as usize];
        let mut be_pos = bus_edge_ptr[..n].to_vec();
        for (e, &[a, b]) in ends.iter().enumerate() {
            bus_edge_idx[be_pos[a] as usize] = (e as u32) << 1;
            be_pos[a] += 1;
            bus_edge_idx[be_pos[b] as usize] = ((e as u32) << 1) | 1;
            be_pos[b] += 1;
        }

        // Per-bus CSR over generators (preserving ascending generator order per bus).
        let mut bus_gen_cnt = vec![0u32; n];
        for row in &gen_vec {
            bus_gen_cnt[row[0] as usize] += 1;
        }
        let mut bus_gen_ptr = vec![0u32; n + 1];
        for i in 0..n {
            bus_gen_ptr[i + 1] = bus_gen_ptr[i] + bus_gen_cnt[i];
        }
        let mut bus_gen_idx = vec![0u32; g];
        let mut bg_pos = bus_gen_ptr[..n].to_vec();
        for (gi, row) in gen_vec.iter().enumerate() {
            let bi = row[0] as usize;
            bus_gen_idx[bg_pos[bi] as usize] = gi as u32;
            bg_pos[bi] += 1;
        }

        let line_has_rate: Vec<u8> = lines.iter().map(|l| l[8].is_finite() as u8).collect();
        let all_lines_rated = line_has_rate.iter().all(|&b| b != 0);
        let gen_bus: Vec<u32> = gen_vec.iter().map(|r| r[0] as u32).collect();

        Box::into_raw(Box::new(Grid {
            angles: Vec::new(),
            plan,
            branch_perm: perm,
            par_edge_splits,
            par_orig_splits,
            bus_edge_ptr,
            bus_edge_idx,
            bus_gen_ptr,
            bus_gen_idx,
            ends,
            buses: raw_buses.to_vec(),
            lines,
            line_has_rate,
            all_lines_rated,
            gen: gen_vec,
            gen_bus,
            thermal_sorted: vec![[0.; 2]; m],
            box_step: vec![[Bound::default(); 2]; n],
            gen_step: vec![[GeneratorStep::default(); 2]; g],
            thermal_step: vec![ThermalStep::default(); m],
            stationarity: vec![[0.; 2]; n],
            branch_out: vec![BranchBusOut::default(); m],
            branch_dr: vec![[0.0; 4]; m],
            tau_box: vec![[[0.0; 2]; 2]; n],
            tau_gen: vec![[[0.0; 2]; 2]; g],
            tau_line: vec![[0.0; 2]; m],
            tau_ang: vec![[0.0; 2]; m],
            gen_db: vec![[0.0; 2]; g],
            dx_cur: vec![[0.0; 4]; n],
            rhs_cor: vec![[0.0; 4]; n],
            rhs_total: vec![[0.0; 4]; n],
            dx_try: vec![[0.0; 4]; n],
            tau_box_try: vec![[[0.0; 2]; 2]; n],
            tau_gen_try: vec![[[0.0; 2]; 2]; g],
            tau_line_try: vec![[0.0; 2]; m],
            tau_ang_try: vec![[0.0; 2]; m],
            gen_db_try: vec![[0.0; 2]; g],
            path: Path {
                boxes: vec![[Pair::default(); 2]; n],
                generators: vec![[Pair::default(); 2]; g],
                lines: vec![[Interior::default(); 2]; m],
                target: 0.,
                push: 0.,
            },
            poisoned: false,
        }))
    })).unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn destroy(grid: *mut Grid) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if !grid.is_null() {
            drop(Box::from_raw(grid));
        }
    }));
}

#[inline]
fn wrap_shift_rad(s: f64) -> f64 {
    let pi = std::f64::consts::PI;
    pi - (pi - s).rem_euclid(2.0 * pi)
}

#[no_mangle]
pub unsafe extern "C" fn transformer_start(
    grid: *const Grid, log_tap: *const f64, shift_rad: *const f64,
    slack_ranked: usize, vm_out: *mut f64, va_out: *mut f64,
) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if grid.is_null() || log_tap.is_null() || shift_rad.is_null() || vm_out.is_null() || va_out.is_null() {
            return -1;
        }
        let model = &*grid;
        if model.poisoned {
            return -1;
        }
        let n = model.buses.len();
        let m = model.lines.len();
        if n == 0 || slack_ranked >= n {
            return -1;
        }
        let lt = slice::from_raw_parts(log_tap, m);
        let sh = slice::from_raw_parts(shift_rad, m);
        let mut weights = Vec::with_capacity(m);
        let mut rhs0 = vec![0.0f64; n];
        let mut rhs1 = vec![0.0f64; n];
        for e in 0..m {
            let orig_e = model.branch_perm[e];
            let lte = lt[orig_e];
            let she_raw = sh[orig_e];
            if !lte.is_finite() || !she_raw.is_finite() {
                return -1;
            }
            let she = wrap_shift_rad(she_raw);
            let gft = model.lines[e][2];
            let bft = model.lines[e][3];
            let w = gft * gft + bft * bft;
            if !w.is_finite() {
                return -1;
            }
            weights.push(w);
            let [a, b] = model.ends[e];
            let w0 = w * lte;
            let w1 = w * she;
            rhs0[a] += w0; rhs0[b] -= w0;
            rhs1[a] += w1; rhs1[b] -= w1;
        }
        if !model.plan.solve_spd_2rhs(&weights, &mut rhs0, &mut rhs1) {
            return -1;
        }
        let vm = slice::from_raw_parts_mut(vm_out, n);
        let va = slice::from_raw_parts_mut(va_out, n);
        let va_slack = rhs1[slack_ranked];
        if !va_slack.is_finite() {
            return -1;
        }
        for i in 0..n {
            let vmi = rhs0[i].exp();
            let vai = rhs1[i] - va_slack;
            if !(vmi > 0.0 && vmi.is_finite() && vai.is_finite()) {
                return -1;
            }
            vm[i] = vmi;
            va[i] = vai;
        }
        0
    })).unwrap_or(-1)
}

#[no_mangle]
pub unsafe extern "C" fn solve(
    grid: *mut Grid, load: *const [f64; 2], bus: *mut [f64; 6], gen: *mut V,
    thermal: *mut [f64; 2], steps: usize, damping: f64, tol: f64, push: f64,
    trace: *mut f64, limits: *mut [f64; 3], recovery: u8,
) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if grid.is_null() || load.is_null() || bus.is_null() || gen.is_null() || thermal.is_null() || trace.is_null() {
            return -1;
        }
        if steps > (i32::MAX - 1) as usize
            || !(damping >= 0.0 && damping.is_finite())
            || !(tol > 0.0 && tol.is_finite())
            || !(push >= 0.0 && push.is_finite())
        {
            return -1;
        }
        if (*grid).poisoned {
            return -1;
        }
        (*grid).poisoned = true;
        let rc = if recovery != 0 {
            iterate::<true>(grid, load, bus, gen, thermal, steps, damping, tol, push, trace, limits)
        } else {
            iterate::<false>(grid, load, bus, gen, thermal, steps, damping, tol, push, trace, limits)
        };
        (*grid).poisoned = false;
        rc
    })).unwrap_or(-1)
}

unsafe fn iterate<const RECOVERY: bool>(
    grid: *mut Grid, load: *const [f64; 2], bus: *mut [f64; 6], gen: *mut V,
    thermal_io: *mut [f64; 2], steps: usize, damping: f64, tol: f64, push: f64,
    trace: *mut f64, limits: *mut [f64; 3],
) -> i32 {
    let model = &mut *grid;
    let n = model.buses.len(); let m = model.lines.len();
    let load = slice::from_raw_parts(load, n);
    let bus = slice::from_raw_parts_mut(bus, n);
    let gen = slice::from_raw_parts_mut(gen, model.gen.len());
    let thermal_user = slice::from_raw_parts_mut(thermal_io, m);
    let trace_sl = slice::from_raw_parts_mut(trace, steps + 1);

    // Entry finiteness guard: reject NaN/Inf inputs cleanly before touching solver state.
    if !load.iter().flatten().all(|v| v.is_finite())
        || !bus.iter().flatten().all(|v| v.is_finite())
        || !gen.iter().flatten().all(|v| v.is_finite())
        || !thermal_user.iter().flatten().all(|v| v.is_finite())
    {
        return -1;
    }

    for e in 0..m { model.thermal_sorted[e] = thermal_user[model.branch_perm[e]]; }
    model.angles.clear();
    if !limits.is_null() {
        let rows = slice::from_raw_parts(limits, m);
        for r in rows {
            if r[0].is_nan() || r[1].is_nan() || r[0] > r[1] || !r[2].is_finite() {
                return -1;
            }
        }
        model.angles.reserve(m);
        for e in 0..m { model.angles.push((rows[model.branch_perm[e]], Pair::default())); }
    }

    // Snapshot initial state before cold/warm solve so saddle escape can restart cleanly if needed.
    let save_init = !RECOVERY && steps >= 16;
    let init_snap = if save_init {
        Some((
            bus.to_vec(),
            gen.to_vec(),
            model.thermal_sorted.clone(),
            model.angles.iter().map(|(r, _)| *r).collect::<Vec<[f64; 3]>>(),
        ))
    } else {
        None
    };

    let mut k_final = model.run_ipm_loop::<RECOVERY>(load, bus, gen, steps, damping, tol, push, trace_sl);
    if k_final < 0 {
        return k_final;
    }

    // Post-convergence second-order inertia check and saddle escape (non-recovery solves):
    // Factor the converged KKT system once with local shifts disabled at reg_check = 5e-4.
    // If negative pivots exceed 2n, attempt a monotone global-inertia solve from the initial
    // start and keep whichever converged KKT point achieves strictly lower objective cost.
    if let Some((bus_init, gen_init, th_init, ang_init)) = init_snap {
        model.path.push = 1e-10;
        model.path.target = 1e-12;
        let _ = model.assemble_affine(bus, gen, load, 5e-4, THERMAL_HESS_CAP, 0.0);
        let check_ok = model.plan.factor_and_solve_affine::<2>(false).is_some();
        let neg_excess = if check_ok {
            model.plan.negative.saturating_sub(2 * n)
        } else {
            0
        };
        if neg_excess > 0 {
            let bus_conv = bus.to_vec();
            let gen_conv = gen.to_vec();
            let th_conv = model.thermal_sorted.clone();
            let ang_conv: Vec<[f64; 3]> = model.angles.iter().map(|(r, _)| *r).collect();

            bus.copy_from_slice(&bus_init);
            gen.copy_from_slice(&gen_init);
            model.thermal_sorted.copy_from_slice(&th_init);
            for (e, (row, pair)) in model.angles.iter_mut().enumerate() {
                *row = ang_init[e];
                *pair = Pair::default();
            }
            let esc_steps = steps.max(120);
            let mut esc_trace = vec![f64::NAN; esc_steps + 1];
            let esc_k = model.run_ipm_loop::<true>(
                load, bus, gen, esc_steps, damping, tol, push.max(0.2), &mut esc_trace,
            );
            let escaped = if esc_k >= 0 {
                let dc = model.scaled_cost_delta(&gen_conv, gen);
                dc.is_finite() && dc < 0.0
            } else {
                false
            };
            if escaped {
                let ku = k_final as usize;
                let ek = esc_k as usize;
                let k_out = (ku + ek).min(steps);
                if ku + ek <= steps {
                    for j in 1..=ek {
                        trace_sl[ku + j] = esc_trace[j];
                    }
                } else {
                    trace_sl[k_out] = esc_trace[ek];
                }
                k_final = k_out as i32;
            } else {
                bus.copy_from_slice(&bus_conv);
                gen.copy_from_slice(&gen_conv);
                model.thermal_sorted.copy_from_slice(&th_conv);
                for (e, (row, _)) in model.angles.iter_mut().enumerate() {
                    *row = ang_conv[e];
                }
            }
        }
    }

    for e in 0..m { thermal_user[model.branch_perm[e]] = model.thermal_sorted[e]; }
    if !limits.is_null() {
        for (e, (row, _)) in model.angles.iter().enumerate() {
            (*limits.add(model.branch_perm[e]))[2] = row[2];
        }
    }
    k_final
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sym4_neg_eigenvalues(mut a: M) -> usize {
        // Exact cyclic Jacobi diagonalization for 4x4 symmetric matrices.
        for _ in 0..40 {
            for p in 0..4 {
                for q in (p + 1)..4 {
                    let apq = a[p][q];
                    if apq.abs() < 1e-15 { continue; }
                    let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
                    let t = if tau >= 0.0 {
                        1.0 / (tau + (1.0 + tau * tau).sqrt())
                    } else {
                        -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                    };
                    let c = (1.0 + t * t).sqrt().recip();
                    let s = t * c;
                    let app = a[p][p];
                    let aqq = a[q][q];
                    a[p][p] = app - t * apq;
                    a[q][q] = aqq + t * apq;
                    a[p][q] = 0.0;
                    a[q][p] = 0.0;
                    for r in 0..4 {
                        if r == p || r == q { continue; }
                        let arp = a[r][p];
                        let arq = a[r][q];
                        a[r][p] = c * arp - s * arq;
                        a[p][r] = a[r][p];
                        a[r][q] = s * arp + c * arq;
                        a[q][r] = a[r][q];
                    }
                }
            }
        }
        (0..4).filter(|&i| a[i][i] < 0.0).count()
    }

    #[test]
    fn chunks_outnumber_workers() {
        let pool = ThreadPool::new(2);
        let counts = [const { AtomicUsize::new(0) }; 5];
        pool.run_chunks(counts.len(), |i| { counts[i].fetch_add(1, Ordering::Relaxed); });
        assert!(counts.iter().all(|count| count.load(Ordering::Relaxed) == 1));
    }

    #[test]
    fn test_thread_pool_panic_safety() {
        let pool = ThreadPool::new(4);
        // 1. Main-thread panic inside parallel region must not leave workers dangling.
        let r1 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.run(4, |tid, _| {
                if tid == 0 { panic!("intentional main panic"); }
            });
        }));
        assert!(r1.is_err());
        // Pool remains clean and functional afterwards.
        let sum = AtomicUsize::new(0);
        pool.run(4, |tid, _| { sum.fetch_add(tid + 1, Ordering::Relaxed); });
        assert_eq!(sum.load(Ordering::Relaxed), 10);

        // 2. Worker-thread panic must not deadlock main thread and must propagate panic.
        let r2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.run(4, |tid, _| {
                if tid == 2 { panic!("intentional worker panic"); }
            });
        }));
        assert!(r2.is_err());
        // Pool recovers cleanly for subsequent work.
        let sum2 = AtomicUsize::new(0);
        pool.run(4, |tid, _| { sum2.fetch_add(tid + 1, Ordering::Relaxed); });
        assert_eq!(sum2.load(Ordering::Relaxed), 10);

        // 3. Simulated fork() PID mismatch falls back cleanly to sequential execution.
        let mut forked = ThreadPool::new(2);
        assert_eq!(forked.pid, std::process::id());
        forked.pid = std::process::id().wrapping_add(1);
        let ran = AtomicUsize::new(0);
        forked.run(2, |tid, nw| {
            assert_eq!(tid, 0);
            assert_eq!(nw, 1);
            ran.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(ran.load(Ordering::Relaxed), 1);
        // Restore real PID before drop so test worker thread joins cleanly.
        forked.pid = std::process::id();
    }

    #[test]
    fn test_factor_4x4_sym() {
        let mut d = ZERO;
        for i in 0..2 { d[i][i + 2] = 1.; d[i + 2][i] = 1.; }
        let (inv, neg) = factor_4x4_sym(d).unwrap();
        assert_eq!(neg, 2);
        let prod = product(d, inv);
        for i in 0..4 { for j in 0..4 { assert!((prod[i][j] - if i == j { 1.0 } else { 0.0 }).abs() < 1e-13); } }
        assert!(factor_4x4_sym(ZERO).is_none());

        // Adversarial positive-C counterexample (caused false neg=2 in old fast Schur path):
        // Eigenvalues of [[1,0,1,0],[0,1,0,1],[1,0,2,0],[0,1,0,2]] are (3 +/- sqrt(5))/2 > 0 -> neg = 0.
        let pos_c: M = [
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [1.0, 0.0, 2.0, 0.0],
            [0.0, 1.0, 0.0, 2.0],
        ];
        let (inv_pc, neg_pc) = factor_4x4_sym(pos_c).unwrap();
        assert_eq!(neg_pc, 0);
        assert_eq!(neg_pc, sym4_neg_eigenvalues(pos_c));
        let prod_pc = product(pos_c, inv_pc);
        for i in 0..4 { for j in 0..4 { assert!((prod_pc[i][j] - if i == j { 1.0 } else { 0.0 }).abs() < 1e-13); } }

        // Stress-test exact inertia and inverse accuracy on 600 random symmetric 4x4 matrices
        // (including positive-C, indefinite-C, negative-C, and near-singular scales).
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_f = || -> f64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
        };
        for case_idx in 0..600 {
            let mut a = ZERO;
            for r in 0..4 {
                for c in r..4 {
                    let v = 3.0 * next_f();
                    a[r][c] = v;
                    a[c][r] = v;
                }
            }
            if case_idx < 300 {
                // KKT-like with possibly positive C block (simulating Schur fill-in).
                a[0][0] = 2.0 + 5.0 * next_f().abs();
                a[1][1] = 2.0 + 5.0 * next_f().abs();
                a[2][2] = 2.0 * next_f();
                a[3][3] = 2.0 * next_f();
            }
            if let Some((inv_a, neg_a)) = factor_4x4_sym(a) {
                let prod_a = product(a, inv_a);
                let mut err_id = 0.0f64;
                for r in 0..4 {
                    for c in 0..4 {
                        err_id = err_id.max((prod_a[r][c] - if r == c { 1.0 } else { 0.0 }).abs());
                    }
                }
                assert!(err_id < 1e-10, "case={case_idx} err_id={err_id:e}");
                // Check inertia whenever well-conditioned (away from exact zero eigenvalue).
                if err_id < 1e-11 {
                    let neg_ref = sym4_neg_eigenvalues(a);
                    assert_eq!(neg_a, neg_ref, "inertia mismatch on case={case_idx}");
                }
            }
        }
    }

    #[test]
    fn test_sincos_batch8() {
        let mut max_err = 0.0f64;
        for blk in 0..1000 {
            let mut x = [0.0f64; 8];
            for j in 0..8 { x[j] = -50.0 + (blk * 8 + j) as f64 * 0.0125; }
            let (sv, cv) = sincos_batch8(x);
            for j in 0..8 {
                let (sr, cr) = x[j].sin_cos();
                max_err = max_err.max((sv[j] - sr).abs()).max((cv[j] - cr).abs());
            }
        }
        assert!(max_err < 1e-15, "max_err={:e}", max_err);
    }

    #[test]
    fn test_syrk_lower_rm_parity() {
        let mut seed: u64 = 0x1234_5678_9abc_def0;
        let mut next_f = || -> f64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
        };
        for &(nb, wb) in &[(1usize, 1usize), (3, 4), (4, 8), (7, 13), (12, 17), (19, 25)] {
            let m_rows = 4 * nb;
            let kw = 4 * wb;
            let ld = m_rows + 4;
            let mut l_cm = vec![0.0f64; kw * ld];
            let mut a_cm = vec![0.0f64; kw * ld];
            for k in 0..kw {
                for r in 0..m_rows {
                    l_cm[k * ld + r] = next_f();
                    a_cm[k * ld + r] = next_f();
                }
            }
            let mut u_rm = vec![0.0f64; m_rows * m_rows];
            // Test full call and split row-band call.
            let mid = (nb / 2) * 4;
            syrk_lower_rm(m_rows, kw, ld, &l_cm, &a_cm, &mut u_rm[..mid * m_rows], m_rows, 0, mid);
            syrk_lower_rm(m_rows, kw, ld, &l_cm, &a_cm, &mut u_rm[mid * m_rows..], m_rows, mid, m_rows);
            for pb in 0..nb {
                for qb in 0..=pb {
                    for rr in 0..4 {
                        let i = 4 * pb + rr;
                        for cc in 0..4 {
                            let j = 4 * qb + cc;
                            let mut ref_v = 0.0f64;
                            for k in 0..kw {
                                ref_v += l_cm[k * ld + i] * a_cm[k * ld + j];
                            }
                            assert!(
                                (u_rm[i * m_rows + j] - ref_v).abs() < 1e-11,
                                "syrk parity fail nb={nb} wb={wb} i={i} j={j}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_supernodal_plan_solve() {
        let n = 20;
        let mut edges = Vec::new();
        for i in 0..n {
            edges.push([i, (i + 1) % n]);
            if i + 3 < n { edges.push([i, i + 3]); }
            if i + 7 < n { edges.push([i, i + 7]); }
        }
        let rank = fast_min_fill_and_postorder(n, &edges);
        let ranked_edges: Vec<[usize; 2]> = edges.iter().map(|&[a, b]| [rank[a], rank[b]]).collect();
        let mut plan = Plan::new(n, &ranked_edges);
        for k in 0..n {
            let mut d = ZERO;
            d[0][0] = 5.0 + k as f64 * 0.1; d[1][1] = 4.0 + k as f64 * 0.05;
            d[2][2] = -2.0; d[3][3] = -2.5;
            d[0][2] = 0.8; d[2][0] = 0.8; d[1][3] = -0.7; d[3][1] = -0.7;
            plan.orig_diag[k] = d;
            plan.rhs[k] = [1.0, -0.5, 0.25, 0.75];
        }
        for idx in 0..plan.orig_u.len() {
            let mut o = ZERO;
            o[0][0] = -0.3; o[1][1] = -0.2; o[0][2] = 0.1; o[2][0] = -0.15; o[1][3] = 0.12; o[3][1] = -0.11;
            plan.orig_off[idx] = o;
        }
        let rhs_copy = plan.rhs.clone();
        plan.factor_and_solve_affine::<2>(false).unwrap();
        assert_eq!(plan.negative, 2 * n);
        plan.rhs = rhs_copy.clone();
        plan.factor_and_solve_affine::<1>(true).unwrap();
        assert_eq!(plan.negative, 2 * n);
        let mut x = std::mem::take(&mut plan.rhs);
        let res = plan.refine_solution(&mut x, &rhs_copy, 1e-5);
        assert!(res < 1e-13, "res={:e}", res);
    }

    #[test]
    fn test_plan_non_postorder_safe_fallback() {
        // Deliberately interleaved non-postorder labels (0-2, 1-3, 2-4, 3-4) must solve cleanly.
        let n = 10;
        let edges = vec![[0, 2], [1, 3], [2, 6], [3, 7], [4, 8], [5, 8], [6, 9], [7, 9], [8, 9]];
        let mut plan = Plan::new(n, &edges);
        for k in 0..n {
            let mut d = ZERO;
            d[0][0] = 4.0; d[1][1] = 3.5; d[2][2] = -1.5; d[3][3] = -1.8;
            d[0][2] = 0.5; d[2][0] = 0.5; d[1][3] = -0.4; d[3][1] = -0.4;
            plan.orig_diag[k] = d;
            plan.rhs[k] = [1.0, 0.5, -0.5, 0.25];
        }
        for idx in 0..plan.orig_u.len() {
            let mut o = ZERO;
            o[0][0] = -0.2; o[1][1] = -0.15;
            plan.orig_off[idx] = o;
        }
        let rhs_copy = plan.rhs.clone();
        plan.factor_and_solve_affine::<1>(true).unwrap();
        let mut x = std::mem::take(&mut plan.rhs);
        let res = plan.refine_solution(&mut x, &rhs_copy, 1e-5);
        assert!(res < 1e-13, "non-postorder res={:e}", res);
    }

    #[test]
    fn test_max_nan_unbounded_pair_and_mcc_dt() {
        assert!(max_nan(0.0, f64::NAN).is_nan());
        assert!(max_nan(f64::NAN, 0.0).is_nan());
        assert_eq!(max_nan(1.5, 2.5), 2.5);

        assert_eq!(normal(4.5, f64::NEG_INFINITY, f64::INFINITY, 0.0), 0.0);
        assert_eq!(normal(4.5, f64::NEG_INFINITY, f64::INFINITY, 0.25), 0.25);
        assert!(normal(f64::NAN, f64::NEG_INFINITY, f64::INFINITY, 0.0).is_nan());

        // Gondzio MCC double-negative guard: s_try < 0 and z_try < 0 must NOT cancel sign.
        let dt_neg = mcc_dt(-0.02, -0.02, 0.1, 10.0);
        assert!(dt_neg > 0.0, "expected positive correction on double-negative, got {dt_neg}");
    }

    #[test]
    fn test_connected_components() {
        assert_eq!(count_connected_components(0, &[]), 0);
        assert_eq!(count_connected_components(1, &[]), 1);
        assert_eq!(count_connected_components(4, &[[0, 1], [1, 2], [2, 3]]), 1);
        assert_eq!(count_connected_components(4, &[[0, 1], [2, 3]]), 2);
        assert_eq!(count_connected_components(5, &[[0, 1], [1, 0], [3, 4]]), 3);
        assert_eq!(count_connected_components(3, &[[0, 3]]), usize::MAX);
    }

    #[test]
    fn test_transformer_start_standalone_matches_plan_and_stiff() {
        let n = 12;
        let edges = vec![
            [0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0],
            [1, 6], [6, 7], [7, 8], [8, 9], [9, 10], [10, 11], [11, 2], [3, 8], [1, 2],
        ];
        let weights: Vec<f64> = (0..edges.len()).map(|e| 10.0 + 3.5 * (e as f64)).collect();
        let log_tap: Vec<f64> = (0..edges.len()).map(|e| 0.02 * ((e as f64) - 5.0)).collect();
        let shift: Vec<f64> = (0..edges.len()).map(|e| 0.05 * ((e % 4) as f64 - 1.5)).collect();
        let slack = 4usize;

        let mut vm = vec![0.0; n];
        let mut va = vec![0.0; n];
        let rc = solve_laplacian_2rhs_standalone(n, &edges, &weights, &log_tap, &shift, slack, &mut vm, &mut va);
        assert_eq!(rc, 0);
        assert!(va[slack].abs() < 1e-15);

        let mut rhs0 = vec![0.0; n];
        let mut rhs1 = vec![0.0; n];
        let mut lhs0 = vec![0.0; n];
        let x0: Vec<f64> = vm.iter().map(|v| v.ln()).collect();
        for i in 0..n { lhs0[i] = x0[i]; }
        for (e, &[a, b]) in edges.iter().enumerate() {
            let w = weights[e];
            rhs0[a] += w * log_tap[e]; rhs0[b] -= w * log_tap[e];
            rhs1[a] += w * shift[e]; rhs1[b] -= w * shift[e];
            lhs0[a] += w * (x0[a] - x0[b]); lhs0[b] -= w * (x0[a] - x0[b]);
        }
        for i in 0..n {
            assert!((lhs0[i] - rhs0[i]).abs() < 1e-12, "vm eq mismatch at {i}");
        }
        let rank = fast_min_fill_and_postorder(n, &edges);
        let ranked_edges: Vec<[usize; 2]> = edges.iter().map(|&[a, b]| [rank[a], rank[b]]).collect();
        let plan = Plan::new(n, &ranked_edges);
        let mut p_rhs0 = vec![0.0; n];
        let mut p_rhs1 = vec![0.0; n];
        for i in 0..n { p_rhs0[rank[i]] = rhs0[i]; p_rhs1[rank[i]] = rhs1[i]; }
        assert!(plan.solve_spd_2rhs(&weights, &mut p_rhs0, &mut p_rhs1));
        let va_s = p_rhs1[rank[slack]];
        for i in 0..n {
            let rk = rank[i];
            assert!((vm[i] - p_rhs0[rk].exp()).abs() < 1e-13);
            assert!((va[i] - (p_rhs1[rk] - va_s)).abs() < 1e-13);
        }

        // Stiff 1e16-weight branch must stay SPD and finite without NaN/Inf.
        let mut stiff_w = weights.clone();
        stiff_w[0] = 1e16;
        assert_eq!(solve_laplacian_2rhs_standalone(n, &edges, &stiff_w, &log_tap, &shift, slack, &mut vm, &mut va), 0);
        assert!(vm.iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(va.iter().all(|v| v.is_finite()));

        let mut sr0 = vec![0.0; n];
        let mut sr1 = vec![0.0; n];
        for (e, &[a, b]) in ranked_edges.iter().enumerate() {
            let w = stiff_w[e];
            sr0[a] += w * log_tap[e]; sr0[b] -= w * log_tap[e];
            sr1[a] += w * shift[e]; sr1[b] -= w * shift[e];
        }
        assert!(plan.solve_spd_2rhs(&stiff_w, &mut sr0, &mut sr1));
        assert!(sr0.iter().all(|v| v.is_finite()) && sr1.iter().all(|v| v.is_finite()));

        // Invalid inputs rejected cleanly.
        assert_eq!(solve_laplacian_2rhs_standalone(n, &edges, &weights, &log_tap, &shift, n, &mut vm, &mut va), -1);
    }
}
