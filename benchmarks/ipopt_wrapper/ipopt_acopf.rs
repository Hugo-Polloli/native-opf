//! Direct compiled Rust -> C++ IPOPT (libipopt-3.dll) AC-OPF solver with exact
//! analytical sparse polar-coordinate derivatives. Zero Python / CasADi VM overhead.
//! Uses the exact same AC-OPF physics, bounds, cost_scale, and thermal conventions
//! as grid_newton.rs and SparseAudit.

use std::collections::BTreeMap;
use std::ffi::{c_char, c_double, c_int, c_void, CString};
use std::slice;
use std::time::Instant;

// Minimal Win32 dynamic loader for libipopt-3.dll (no external crates required).
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(lpLibFileName: *const c_char) -> *mut c_void;
    fn GetProcAddress(hModule: *mut c_void, lpProcName: *const c_char) -> *mut c_void;
}

type Index = c_int;
type Number = c_double;
type Bool = c_int;
type IpoptProblem = *mut c_void;

type EvalFCb = unsafe extern "C" fn(Index, *const Number, Bool, *mut Number, *mut c_void) -> Bool;
type EvalGradFCb =
    unsafe extern "C" fn(Index, *const Number, Bool, *mut Number, *mut c_void) -> Bool;
type EvalGCb =
    unsafe extern "C" fn(Index, *const Number, Bool, Index, *mut Number, *mut c_void) -> Bool;
type EvalJacGCb = unsafe extern "C" fn(
    Index,
    *const Number,
    Bool,
    Index,
    Index,
    *mut Index,
    *mut Index,
    *mut Number,
    *mut c_void,
) -> Bool;
type EvalHCb = unsafe extern "C" fn(
    Index,
    *const Number,
    Bool,
    Number,
    Index,
    *const Number,
    Bool,
    Index,
    *mut Index,
    *mut Index,
    *mut Number,
    *mut c_void,
) -> Bool;
type IntermediateCb = unsafe extern "C" fn(
    Index,
    Index,
    Number,
    Number,
    Number,
    Number,
    Number,
    Number,
    Number,
    Number,
    Index,
    *mut c_void,
) -> Bool;

type FnCreateIpoptProblem = unsafe extern "C" fn(
    Index,
    *mut Number,
    *mut Number,
    Index,
    *mut Number,
    *mut Number,
    Index,
    Index,
    Index,
    EvalFCb,
    EvalGCb,
    EvalGradFCb,
    EvalJacGCb,
    EvalHCb,
) -> IpoptProblem;
type FnFreeIpoptProblem = unsafe extern "C" fn(IpoptProblem);
type FnAddIpoptStrOption = unsafe extern "C" fn(IpoptProblem, *const c_char, *const c_char) -> Bool;
type FnAddIpoptNumOption = unsafe extern "C" fn(IpoptProblem, *const c_char, Number) -> Bool;
type FnAddIpoptIntOption = unsafe extern "C" fn(IpoptProblem, *const c_char, Index) -> Bool;
type FnSetIntermediateCallback = unsafe extern "C" fn(IpoptProblem, IntermediateCb) -> Bool;
type FnIpoptSolve = unsafe extern "C" fn(
    IpoptProblem,
    *mut Number,
    *mut Number,
    *mut Number,
    *mut Number,
    *mut Number,
    *mut Number,
    *mut c_void,
) -> Index;

struct IpoptApi {
    create: FnCreateIpoptProblem,
    free: FnFreeIpoptProblem,
    add_str: FnAddIpoptStrOption,
    add_num: FnAddIpoptNumOption,
    add_int: FnAddIpoptIntOption,
    set_inter: FnSetIntermediateCallback,
    solve: FnIpoptSolve,
}

impl IpoptApi {
    unsafe fn load(dll_path: *const c_char) -> Option<Self> {
        let h = LoadLibraryA(dll_path);
        if h.is_null() {
            return None;
        }
        macro_rules! sym {
            ($name:literal, $ty:ty) => {{
                let cname = CString::new($name).ok()?;
                let p = GetProcAddress(h, cname.as_ptr());
                if p.is_null() {
                    return None;
                }
                std::mem::transmute::<*mut c_void, $ty>(p)
            }};
        }
        Some(Self {
            create: sym!("CreateIpoptProblem", FnCreateIpoptProblem),
            free: sym!("FreeIpoptProblem", FnFreeIpoptProblem),
            add_str: sym!("AddIpoptStrOption", FnAddIpoptStrOption),
            add_num: sym!("AddIpoptNumOption", FnAddIpoptNumOption),
            add_int: sym!("AddIpoptIntOption", FnAddIpoptIntOption),
            set_inter: sym!("SetIntermediateCallback", FnSetIntermediateCallback),
            solve: sym!("IpoptSolve", FnIpoptSolve),
        })
    }
}

#[derive(Copy, Clone)]
struct Flow {
    value: f64,
    jac: [f64; 4],
    hess: [[f64; 4]; 4],
}

#[inline(always)]
fn flow(vi: f64, vj: f64, own: f64, cross: f64, angle: f64) -> Flow {
    let a = vi * vj * angle;
    let d = vi * vj * cross;
    Flow {
        value: own * vi * vi + d,
        jac: [2. * own * vi + vj * cross, a, vi * cross, -a],
        hess: [
            [2. * own, vj * angle, cross, -vj * angle],
            [vj * angle, -d, vi * angle, d],
            [cross, vi * angle, 0., -vi * angle],
            [-vj * angle, d, -vi * angle, -d],
        ],
    }
}

struct BranchSideSlots {
    // Jacobian slots for P_inj[i] (4 vars) and Q_inj[i] (4 vars)
    jp: [usize; 4],
    jq: [usize; 4],
    // Optional thermal Jacobian slots (4 vars) if rated
    jth: [usize; 4],
    // Lower-triangular Hessian slots for the 4x4 block over [vi, ai, vj, aj]
    h: [[usize; 4]; 4],
}

struct BranchData {
    a: usize,
    b: usize,
    // ff, ft, tt, tf as (G, B) pairs
    c: [f64; 8],
    ja: [usize; 2],
    rated_idx: Option<usize>,
    slots: [BranchSideSlots; 2],
}

pub struct AcopfProblem {
    api: IpoptApi,
    prob: IpoptProblem,
    nb: usize,
    ng: usize,
    n_rated: usize,
    // Static bus/gen data
    gs: Vec<f64>,
    bs: Vec<f64>,
    gen_bus: Vec<usize>,
    c2: Vec<f64>,
    c1: Vec<f64>,
    c0: Vec<f64>,
    // Precomputed slots
    shunt_jp: Vec<usize>,
    shunt_jq: Vec<usize>,
    shunt_h: Vec<usize>,
    gen_jp: Vec<usize>,
    gen_jq: Vec<usize>,
    gen_h: Vec<Option<usize>>,
    branches: Vec<BranchData>,
    // Sparsity patterns
    jac_rows: Vec<Index>,
    jac_cols: Vec<Index>,
    hess_rows: Vec<Index>,
    hess_cols: Vec<Index>,
    // Live demand (updated per solve)
    pd: Vec<f64>,
    qd: Vec<f64>,
    // Telemetry per solve
    last_iters: i32,
    cb_ns: u64,
    cb_evals: u32,
}

unsafe extern "C" fn cb_eval_f(
    _n: Index,
    x: *const Number,
    _new_x: Bool,
    obj_value: *mut Number,
    user_data: *mut c_void,
) -> Bool {
    let p = &mut *(user_data as *mut AcopfProblem);
    let t0 = Instant::now();
    let x = slice::from_raw_parts(x, 2 * p.nb + 2 * p.ng);
    let pg = &x[2 * p.nb..2 * p.nb + p.ng];
    let mut sum = 0.0;
    for g in 0..p.ng {
        let v = pg[g];
        sum += p.c2[g] * v * v + p.c1[g] * v + p.c0[g];
    }
    *obj_value = sum;
    p.cb_ns += t0.elapsed().as_nanos() as u64;
    1
}

unsafe extern "C" fn cb_eval_grad_f(
    n: Index,
    x: *const Number,
    _new_x: Bool,
    grad_f: *mut Number,
    user_data: *mut c_void,
) -> Bool {
    let p = &mut *(user_data as *mut AcopfProblem);
    let t0 = Instant::now();
    let n = n as usize;
    let x = slice::from_raw_parts(x, n);
    let grad = slice::from_raw_parts_mut(grad_f, n);
    grad.fill(0.0);
    let off = 2 * p.nb;
    for g in 0..p.ng {
        grad[off + g] = 2.0 * p.c2[g] * x[off + g] + p.c1[g];
    }
    p.cb_ns += t0.elapsed().as_nanos() as u64;
    1
}

unsafe extern "C" fn cb_eval_g(
    n: Index,
    x: *const Number,
    _new_x: Bool,
    m: Index,
    g_out: *mut Number,
    user_data: *mut c_void,
) -> Bool {
    let p = &mut *(user_data as *mut AcopfProblem);
    let t0 = Instant::now();
    let x = slice::from_raw_parts(x, n as usize);
    let g = slice::from_raw_parts_mut(g_out, m as usize);
    let nb = p.nb;
    let nr = p.n_rated;
    let vm = &x[0..nb];
    let va = &x[nb..2 * nb];
    let pg = &x[2 * nb..2 * nb + p.ng];
    let qg = &x[2 * nb + p.ng..];

    for i in 0..nb {
        let v2 = vm[i] * vm[i];
        g[i] = -p.pd[i] - p.gs[i] * v2;
        g[nb + i] = -p.qd[i] + p.bs[i] * v2;
    }
    for k in 0..p.ng {
        let b = p.gen_bus[k];
        g[b] += pg[k];
        g[nb + b] += qg[k];
    }
    for (e, br) in p.branches.iter().enumerate() {
        g[2 * nb + 2 * nr + e] = va[br.a] - va[br.b];
        let (sin, cos) = (va[br.a] - va[br.b]).sin_cos();
        for side in 0..2 {
            let (i, j, s) = if side == 0 {
                (br.a, br.b, sin)
            } else {
                (br.b, br.a, -sin)
            };
            let z = side * 4;
            let c = br.c[z + 2] * cos + br.c[z + 3] * s;
            let d = br.c[z + 2] * s - br.c[z + 3] * cos;
            let vi = vm[i];
            let vj = vm[j];
            let pf = br.c[z] * vi * vi + vi * vj * c;
            let qf = -br.c[z + 1] * vi * vi + vi * vj * d;
            g[i] -= pf;
            g[nb + i] -= qf;
            if let Some(r) = br.rated_idx {
                g[2 * nb + side * nr + r] = pf * pf + qf * qf;
            }
        }
    }
    p.cb_ns += t0.elapsed().as_nanos() as u64;
    p.cb_evals += 1;
    1
}

unsafe extern "C" fn cb_eval_jac_g(
    n: Index,
    x: *const Number,
    _new_x: Bool,
    _m: Index,
    nele_jac: Index,
    i_row: *mut Index,
    j_col: *mut Index,
    values: *mut Number,
    user_data: *mut c_void,
) -> Bool {
    let p = &mut *(user_data as *mut AcopfProblem);
    let nnz = nele_jac as usize;
    if values.is_null() {
        slice::from_raw_parts_mut(i_row, nnz).copy_from_slice(&p.jac_rows);
        slice::from_raw_parts_mut(j_col, nnz).copy_from_slice(&p.jac_cols);
        return 1;
    }
    let t0 = Instant::now();
    let x = slice::from_raw_parts(x, n as usize);
    let vals = slice::from_raw_parts_mut(values, nnz);
    vals.fill(0.0);
    let nb = p.nb;
    let vm = &x[0..nb];
    let va = &x[nb..2 * nb];

    for i in 0..nb {
        vals[p.shunt_jp[i]] -= 2.0 * p.gs[i] * vm[i];
        vals[p.shunt_jq[i]] += 2.0 * p.bs[i] * vm[i];
    }
    for k in 0..p.ng {
        vals[p.gen_jp[k]] += 1.0;
        vals[p.gen_jq[k]] += 1.0;
    }
    for br in &p.branches {
        vals[br.ja[0]] = 1.;
        vals[br.ja[1]] = -1.;
        let (sin, cos) = (va[br.a] - va[br.b]).sin_cos();
        for side in 0..2 {
            let (i, j, s) = if side == 0 {
                (br.a, br.b, sin)
            } else {
                (br.b, br.a, -sin)
            };
            let z = side * 4;
            let c = br.c[z + 2] * cos + br.c[z + 3] * s;
            let d = br.c[z + 2] * s - br.c[z + 3] * cos;
            let pf = flow(vm[i], vm[j], br.c[z], c, -d);
            let qf = flow(vm[i], vm[j], -br.c[z + 1], d, c);
            let sl = &br.slots[side];
            for u in 0..4 {
                vals[sl.jp[u]] -= pf.jac[u];
                vals[sl.jq[u]] -= qf.jac[u];
            }
            if br.rated_idx.is_some() {
                for u in 0..4 {
                    vals[sl.jth[u]] += 2.0 * (pf.value * pf.jac[u] + qf.value * qf.jac[u]);
                }
            }
        }
    }
    p.cb_ns += t0.elapsed().as_nanos() as u64;
    1
}

unsafe extern "C" fn cb_eval_h(
    n: Index,
    x: *const Number,
    _new_x: Bool,
    obj_factor: Number,
    m: Index,
    lambda: *const Number,
    _new_lambda: Bool,
    nele_hess: Index,
    i_row: *mut Index,
    j_col: *mut Index,
    values: *mut Number,
    user_data: *mut c_void,
) -> Bool {
    let p = &mut *(user_data as *mut AcopfProblem);
    let nnz = nele_hess as usize;
    if values.is_null() {
        slice::from_raw_parts_mut(i_row, nnz).copy_from_slice(&p.hess_rows);
        slice::from_raw_parts_mut(j_col, nnz).copy_from_slice(&p.hess_cols);
        return 1;
    }
    let t0 = Instant::now();
    let x = slice::from_raw_parts(x, n as usize);
    let lam = slice::from_raw_parts(lambda, m as usize);
    let vals = slice::from_raw_parts_mut(values, nnz);
    vals.fill(0.0);
    let nb = p.nb;
    let nr = p.n_rated;
    let vm = &x[0..nb];
    let va = &x[nb..2 * nb];

    // Objective quadratic term
    if obj_factor != 0.0 {
        for g in 0..p.ng {
            if let Some(slot) = p.gen_h[g] {
                vals[slot] += obj_factor * 2.0 * p.c2[g];
            }
        }
    }
    // Bus shunts
    for i in 0..nb {
        vals[p.shunt_h[i]] += -2.0 * lam[i] * p.gs[i] + 2.0 * lam[nb + i] * p.bs[i];
    }
    // Branch flows and thermal limits
    for br in &p.branches {
        let (sin, cos) = (va[br.a] - va[br.b]).sin_cos();
        for side in 0..2 {
            let (i, j, s) = if side == 0 {
                (br.a, br.b, sin)
            } else {
                (br.b, br.a, -sin)
            };
            let z = side * 4;
            let c = br.c[z + 2] * cos + br.c[z + 3] * s;
            let d = br.c[z + 2] * s - br.c[z + 3] * cos;
            let pf = flow(vm[i], vm[j], br.c[z], c, -d);
            let qf = flow(vm[i], vm[j], -br.c[z + 1], d, c);
            let lp = lam[i];
            let lq = lam[nb + i];
            let mu = match br.rated_idx {
                Some(r) => lam[2 * nb + side * nr + r],
                None => 0.0,
            };
            let sl = &br.slots[side];
            let vars = [i, nb + i, j, nb + j];
            let wp = -lp + 2.0 * mu * pf.value;
            let wq = -lq + 2.0 * mu * qf.value;
            let w2 = 2.0 * mu;
            for r in 0..4 {
                for k in 0..=r {
                    // Only accumulate into lower triangle once per unordered pair
                    let mut hval = wp * pf.hess[r][k] + wq * qf.hess[r][k];
                    if w2 != 0.0 {
                        hval += w2 * (pf.jac[r] * pf.jac[k] + qf.jac[r] * qf.jac[k]);
                    }
                    // Diagonal (r==k) contributes once; off-diagonal (r>k) with vars[r]!=vars[k]
                    // contributes once to the lower-triangular entry.
                    if r == k || vars[r] != vars[k] {
                        vals[sl.h[r][k]] += hval;
                    } else {
                        vals[sl.h[r][k]] += 2.0 * hval;
                    }
                }
            }
        }
    }
    p.cb_ns += t0.elapsed().as_nanos() as u64;
    1
}

unsafe extern "C" fn cb_intermediate(
    _alg_mod: Index,
    iter_count: Index,
    _obj_value: Number,
    _inf_pr: Number,
    _inf_du: Number,
    _mu: Number,
    _d_norm: Number,
    _regularization_size: Number,
    _alpha_du: Number,
    _alpha_pr: Number,
    _ls_trials: Index,
    user_data: *mut c_void,
) -> Bool {
    let p = &mut *(user_data as *mut AcopfProblem);
    p.last_iters = iter_count;
    1
}

#[no_mangle]
pub unsafe extern "C" fn create_ipopt(
    dll_path: *const c_char,
    nb: usize,
    ne: usize,
    ng: usize,
    ends: *const [usize; 2],
    buses: *const [f64; 6],  // gs, bs, vmin, vmax, amin, amax
    lines: *const [f64; 11], // Gff, Bff, Gft, Bft, Gtt, Btt, Gtf, Btf, rate_sq (inf if unrated), angmin, angmax
    gens: *const [f64; 8],   // bus, pmin, pmax, qmin, qmax, c2_n, c1_n, c0_n
) -> *mut AcopfProblem {
    let api = match IpoptApi::load(dll_path) {
        Some(a) => a,
        None => return std::ptr::null_mut(),
    };
    let ends = slice::from_raw_parts(ends, ne);
    let buses = slice::from_raw_parts(buses, nb);
    let lines = slice::from_raw_parts(lines, ne);
    let gens = slice::from_raw_parts(gens, ng);

    let mut rated_map = vec![None; ne];
    let mut n_rated = 0usize;
    for e in 0..ne {
        if lines[e][8].is_finite() {
            rated_map[e] = Some(n_rated);
            n_rated += 1;
        }
    }

    let n = 2 * nb + 2 * ng;
    let m = 2 * nb + 2 * n_rated + ne;

    let mut x_l = vec![0.0; n];
    let mut x_u = vec![0.0; n];
    let mut gs = vec![0.0; nb];
    let mut bs = vec![0.0; nb];
    for i in 0..nb {
        gs[i] = buses[i][0];
        bs[i] = buses[i][1];
        x_l[i] = buses[i][2];
        x_u[i] = buses[i][3];
        x_l[nb + i] = buses[i][4];
        x_u[nb + i] = buses[i][5];
    }
    let mut gen_bus = vec![0usize; ng];
    let mut c2 = vec![0.0; ng];
    let mut c1 = vec![0.0; ng];
    let mut c0 = vec![0.0; ng];
    for k in 0..ng {
        gen_bus[k] = gens[k][0] as usize;
        x_l[2 * nb + k] = gens[k][1];
        x_u[2 * nb + k] = gens[k][2];
        x_l[2 * nb + ng + k] = gens[k][3];
        x_u[2 * nb + ng + k] = gens[k][4];
        c2[k] = gens[k][5];
        c1[k] = gens[k][6];
        c0[k] = gens[k][7];
    }

    let mut g_l = vec![0.0; m];
    let mut g_u = vec![0.0; m];
    for e in 0..ne {
        g_l[m - ne + e] = lines[e][9];
        g_u[m - ne + e] = lines[e][10];
        if let Some(r) = rated_map[e] {
            let lim = lines[e][8];
            g_l[2 * nb + r] = -1e20;
            g_u[2 * nb + r] = lim;
            g_l[2 * nb + n_rated + r] = -1e20;
            g_u[2 * nb + n_rated + r] = lim;
        }
    }

    // Build deduplicated Jacobian & lower-triangular Hessian sparsity patterns
    let mut jmap: BTreeMap<(Index, Index), usize> = BTreeMap::new();
    let mut hmap: BTreeMap<(Index, Index), usize> = BTreeMap::new();
    let mut j_slot = |r: usize, c: usize| -> usize {
        let key = (r as Index, c as Index);
        let next = jmap.len();
        *jmap.entry(key).or_insert(next)
    };
    let mut h_slot = |r: usize, c: usize| -> usize {
        let key = (r.max(c) as Index, r.min(c) as Index);
        let next = hmap.len();
        *hmap.entry(key).or_insert(next)
    };

    let mut shunt_jp = Vec::with_capacity(nb);
    let mut shunt_jq = Vec::with_capacity(nb);
    let mut shunt_h = Vec::with_capacity(nb);
    for i in 0..nb {
        shunt_jp.push(j_slot(i, i));
        shunt_jq.push(j_slot(nb + i, i));
        shunt_h.push(h_slot(i, i));
    }
    let mut gen_jp = Vec::with_capacity(ng);
    let mut gen_jq = Vec::with_capacity(ng);
    let mut gen_h = Vec::with_capacity(ng);
    for k in 0..ng {
        let b = gen_bus[k];
        gen_jp.push(j_slot(b, 2 * nb + k));
        gen_jq.push(j_slot(nb + b, 2 * nb + ng + k));
        if c2[k] != 0.0 {
            gen_h.push(Some(h_slot(2 * nb + k, 2 * nb + k)));
        } else {
            gen_h.push(None);
        }
    }
    let mut branches = Vec::with_capacity(ne);
    for e in 0..ne {
        let [a, b] = ends[e];
        let mut s_arr: [BranchSideSlots; 2] = [
            BranchSideSlots {
                jp: [0; 4],
                jq: [0; 4],
                jth: [0; 4],
                h: [[0; 4]; 4],
            },
            BranchSideSlots {
                jp: [0; 4],
                jq: [0; 4],
                jth: [0; 4],
                h: [[0; 4]; 4],
            },
        ];
        for side in 0..2 {
            let (i, j) = if side == 0 { (a, b) } else { (b, a) };
            let vars = [i, nb + i, j, nb + j];
            for u in 0..4 {
                s_arr[side].jp[u] = j_slot(i, vars[u]);
                s_arr[side].jq[u] = j_slot(nb + i, vars[u]);
                if let Some(r) = rated_map[e] {
                    s_arr[side].jth[u] = j_slot(2 * nb + side * n_rated + r, vars[u]);
                }
            }
            for r in 0..4 {
                for k in 0..=r {
                    let s = h_slot(vars[r], vars[k]);
                    s_arr[side].h[r][k] = s;
                    s_arr[side].h[k][r] = s;
                }
            }
        }
        let mut coeffs = [0.0; 8];
        coeffs.copy_from_slice(&lines[e][0..8]);
        branches.push(BranchData {
            a,
            b,
            c: coeffs,
            ja: [j_slot(m - ne + e, nb + a), j_slot(m - ne + e, nb + b)],
            rated_idx: rated_map[e],
            slots: s_arr,
        });
    }

    let mut jac_rows = vec![0 as Index; jmap.len()];
    let mut jac_cols = vec![0 as Index; jmap.len()];
    for (&(r, c), &idx) in &jmap {
        jac_rows[idx] = r;
        jac_cols[idx] = c;
    }
    let mut hess_rows = vec![0 as Index; hmap.len()];
    let mut hess_cols = vec![0 as Index; hmap.len()];
    for (&(r, c), &idx) in &hmap {
        hess_rows[idx] = r;
        hess_cols[idx] = c;
    }

    let prob = (api.create)(
        n as Index,
        x_l.as_mut_ptr(),
        x_u.as_mut_ptr(),
        m as Index,
        g_l.as_mut_ptr(),
        g_u.as_mut_ptr(),
        jac_rows.len() as Index,
        hess_rows.len() as Index,
        0, // C-style 0-based indexing
        cb_eval_f,
        cb_eval_g,
        cb_eval_grad_f,
        cb_eval_jac_g,
        cb_eval_h,
    );
    if prob.is_null() {
        return std::ptr::null_mut();
    }
    (api.set_inter)(prob, cb_intermediate);

    // Default silent MUMPS setup (caller can override via set_*_option)
    let set_s = |k: &str, v: &str| {
        let ck = CString::new(k).unwrap();
        let cv = CString::new(v).unwrap();
        (api.add_str)(prob, ck.as_ptr(), cv.as_ptr());
    };
    let set_i = |k: &str, v: i32| {
        let ck = CString::new(k).unwrap();
        (api.add_int)(prob, ck.as_ptr(), v);
    };
    set_i("print_level", 0);
    set_s("sb", "yes");
    set_s("linear_solver", "mumps");

    Box::into_raw(Box::new(AcopfProblem {
        api,
        prob,
        nb,
        ng,
        n_rated,
        gs,
        bs,
        gen_bus,
        c2,
        c1,
        c0,
        shunt_jp,
        shunt_jq,
        shunt_h,
        gen_jp,
        gen_jq,
        gen_h,
        branches,
        jac_rows,
        jac_cols,
        hess_rows,
        hess_cols,
        pd: vec![0.0; nb],
        qd: vec![0.0; nb],
        last_iters: 0,
        cb_ns: 0,
        cb_evals: 0,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn set_str_option(
    p: *mut AcopfProblem,
    key: *const c_char,
    val: *const c_char,
) -> i32 {
    let p = &*p;
    (p.api.add_str)(p.prob, key, val)
}

#[no_mangle]
pub unsafe extern "C" fn set_num_option(p: *mut AcopfProblem, key: *const c_char, val: f64) -> i32 {
    let p = &*p;
    (p.api.add_num)(p.prob, key, val)
}

#[no_mangle]
pub unsafe extern "C" fn set_int_option(p: *mut AcopfProblem, key: *const c_char, val: i32) -> i32 {
    let p = &*p;
    (p.api.add_int)(p.prob, key, val)
}

#[no_mangle]
pub unsafe extern "C" fn solve_ipopt(
    p: *mut AcopfProblem,
    pd: *const f64,
    qd: *const f64,
    x: *mut f64,
    lam_g: *mut f64,
    z_l: *mut f64,
    z_u: *mut f64,
    iters_out: *mut i32,
    cb_ms_out: *mut f64,
    evals_out: *mut u32,
) -> i32 {
    let prob_ref = &mut *p;
    prob_ref
        .pd
        .copy_from_slice(slice::from_raw_parts(pd, prob_ref.nb));
    prob_ref
        .qd
        .copy_from_slice(slice::from_raw_parts(qd, prob_ref.nb));
    prob_ref.last_iters = 0;
    prob_ref.cb_ns = 0;
    prob_ref.cb_evals = 0;
    let mut obj_val = 0.0;
    let status = (prob_ref.api.solve)(
        prob_ref.prob,
        x,
        std::ptr::null_mut(),
        &mut obj_val,
        lam_g,
        z_l,
        z_u,
        p as *mut c_void,
    );
    let prob_ref = &*p;
    *iters_out = prob_ref.last_iters;
    *cb_ms_out = (prob_ref.cb_ns as f64) * 1e-6;
    *evals_out = prob_ref.cb_evals;
    status
}

#[no_mangle]
pub unsafe extern "C" fn destroy_ipopt(p: *mut AcopfProblem) {
    if !p.is_null() {
        let boxed = Box::from_raw(p);
        (boxed.api.free)(boxed.prob);
    }
}
