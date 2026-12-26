using ExaModels, ExaModelsPower, MadNLP, Pardiso, CUDA, CUDSS, KernelAbstractions, AcceleratedKernels, SparseArrays, LinearAlgebra
BLAS.set_num_threads(1)

# Coin-HSL Archive libhsl.dll exports standard Fortran ma27ad_/ma27bd_/ma27cd_/ma27id_
# without HSL_jll's extra C helper MA27_version(); provide the version string cleanly.
if haskey(ENV, "JULIA_HSL_LIBRARY_PATH")
    @eval MadNLP.HSL MA27_version() = v"1.0.0"
end

# Fix upstream MadCore 0.12.1 bug in ext/MadCorePardisoExt/pardiso.jl line 100:
# `SparseMatrixCSC{T, Int32}(csc)` creates a detached copy of `csc.nzval`, so MadNLP's
# in-place updates to `kkt.aug_com.nzval` are never seen by Pardiso. Construct a shared-nzval
# Int32 view instead, keeping all upstream PardisoMKL iparms identical.
const _PARDISO_EXT = Base.get_extension(MadNLP.MadCore, :MadCorePardisoExt)
@eval _PARDISO_EXT begin
    function PardisoMKLState(
        csc::SparseMatrixCSC{T};
        opt = PardisoMKLOptions(),
        logger = MadNLPLogger(),
    ) where {T}
        ps = Pardiso.MKLPardisoSolver()
        Pardiso.set_matrixtype!(ps, Pardiso.REAL_SYM_INDEF)
        Pardiso.pardisoinit(ps)
        Pardiso.set_iparm!(ps, 1, 1)
        Pardiso.set_iparm!(ps, 2, opt.pardisomkl_order)
        Pardiso.set_iparm!(ps, 3, 0)
        Pardiso.set_iparm!(ps, 6, 1)
        Pardiso.set_iparm!(ps, 8, opt.pardisomkl_max_iterative_refinement_steps)
        Pardiso.set_iparm!(ps, 10, 12)    # pivot perturbation
        Pardiso.set_iparm!(ps, 11, 2)
        Pardiso.set_iparm!(ps, 13, 1)     # matching strategy
        Pardiso.set_iparm!(ps, 21, 3)     # Bunch-Kaufman pivoting
        Pardiso.set_iparm!(ps, 24, 1)     # parallel factorization
        Pardiso.set_iparm!(ps, 25, 0)     # sequential solve
        Pardiso.set_iparm!(ps, 28, T == Float64 ? 0 : 1)
        Pardiso.set_msglvl!(ps, opt.pardisomkl_msglvl == 0 ? Pardiso.MESSAGE_LEVEL_OFF : Pardiso.MESSAGE_LEVEL_ON)
        csc32 = SparseMatrixCSC(csc.m, csc.n, Int32.(csc.colptr), Int32.(csc.rowval), csc.nzval)
        _set_user_perm!(ps, opt.pardiso_user_perm)
        M = PardisoState(ps, csc32, Vector{T}(undef, csc32.n), opt, logger)
        return _analyze!(M)
    end
end

const CORE_CPU = ExaModelsPower.opf_recipe(; form = Polar())[1]
const CORE_GPU = CUDA.functional() ? ExaModelsPower.opf_recipe(; form = Polar(), backend = CUDABackend())[1] : nothing

# True MATPOWER / PowerModels / ExaModelsPower formulation (novabox):
# non-slack bus voltage angles `va` remain unbounded (-Inf, +Inf); only the reference
# bus is fixed via `ref_buses = [ref]`.
function build_model(io, is_gpu::Bool)
    n, m, k, ref = read!(io, zeros(Int64, 4))
    a = read!(io, zeros(6, n))
    b = read!(io, zeros(8, m))
    e = read!(io, zeros(13, k))
    x = read!(io, zeros(2n + 2m + 4k))
    y = read!(io, zeros(1 + 7k + 2n))
    bus = [(; i, pd = a[1, i], qd = a[2, i], gs = a[3, i], bs = a[4, i]) for i = 1:n]
    gen = [(; i, bus = Int(b[1, i]), c = Tuple(b[6:8, i])) for i = 1:m]
    arc = [(; i, bus = Int(e[i <= k ? 1 : 2, mod1(i, k)])) for i = 1:2k]
    branch = [(; f_idx = i, t_idx = i + k, f_bus = Int(e[1, i]), t_bus = Int(e[2, i]),
        c1 = e[9, i], c2 = e[10, i], c3 = e[5, i], c4 = e[6, i], c5 = e[3, i], c6 = e[4, i],
        c7 = e[7, i], c8 = e[8, i], rate_a = e[11, i]) for i = 1:k]
    d = (; bus, gen, arc, branch, ref_buses = [ref], vmin = a[5, :], vmax = a[6, :],
        pmin = b[2, :], pmax = b[3, :], qmin = b[4, :], qmax = b[5, :], angmin = e[12, :], angmax = e[13, :],
        rate_a = fill(Inf, 2k), branch_ninf = fill(-Inf, k),
        va_start = x[1:n], vm_start = x[n+1:2n], pg_start = x[2n+1:2n+m], qg_start = x[2n+m+1:2n+2m],
        p_start = x[2n+2m+1:end-2k], q_start = x[end-2k+1:end])
    if !is_gpu
        nlp = ExaModel(CORE_CPU, d; prod = true)
        nlp.meta.y0 .= y
        return nlp
    else
        d_dev = ExaModelsPower.convert_data(d, CUDABackend())
        nlp = ExaModel(CORE_GPU, d_dev; prod = true)
        copyto!(nlp.meta.y0, y)
        return nlp
    end
end

function run_gc()
    GC.gc()
    if CUDA.functional()
        CUDA.reclaim()
        CUDA.synchronize()
        vram_free_mb = round(CUDA.free_memory() / 1e6; digits = 1)
    else
        vram_free_mb = -1.0
    end
    println("GC_OK ", vram_free_mb)
end

function run_solve(arm, warm, tol, max_iter, max_wall, bound_relax)
    is_gpu = startswith(arm, "cudss")
    # GC.gc() and CUDA.reclaim() are strictly outside this timed solve via the `gc` command.
    if is_gpu
        CUDA.synchronize()
    end
    t0 = time_ns()
    nlp = open(io -> build_model(io, is_gpu), "input.bin")
    if is_gpu
        CUDA.synchronize()
    end
    t1 = time_ns()
    opts = if arm == "mumps"
        (; preset = MadNLP.AugmentedPreset, linear_solver = MadNLP.MumpsSolver)
    elseif arm == "mumps_qf"
        (; preset = MadNLP.AugmentedPreset, linear_solver = MadNLP.MumpsSolver, barrier = MadNLP.QualityFunctionUpdate())
    elseif arm == "ma27"
        (; preset = MadNLP.AugmentedPreset, linear_solver = MadNLP.Ma27Solver)
    elseif arm == "ma27_qf"
        (; preset = MadNLP.AugmentedPreset, linear_solver = MadNLP.Ma27Solver, barrier = MadNLP.QualityFunctionUpdate())
    elseif arm == "pardiso_1t_cond"
        (; preset = MadNLP.CondensedPreset, linear_solver = MadNLP.PardisoMKLSolver, pardisomkl_num_threads = 1)
    elseif arm == "pardiso_8t_cond"
        (; preset = MadNLP.CondensedPreset, linear_solver = MadNLP.PardisoMKLSolver, pardisomkl_num_threads = 8)
    elseif arm == "pardiso_1t_aug"
        (; preset = MadNLP.AugmentedPreset, linear_solver = MadNLP.PardisoMKLSolver, pardisomkl_num_threads = 1)
    elseif arm == "pardiso_8t_aug"
        (; preset = MadNLP.AugmentedPreset, linear_solver = MadNLP.PardisoMKLSolver, pardisomkl_num_threads = 8)
    elseif arm == "cudss_cond"
        (; preset = MadNLP.CondensedPreset, linear_solver = MadNLP.CUDSSSolver)
    elseif arm == "cudss_cond_mono"
        (; preset = MadNLP.CondensedPreset, linear_solver = MadNLP.CUDSSSolver, barrier = MadNLP.MonotoneUpdate())
    elseif arm == "cudss_shift"
        (; preset = MadNLP.ShiftedPreset, linear_solver = MadNLP.CUDSSSolver)
    else
        error("Unknown arm: $arm")
    end
    s = MadNLPSolver(nlp;
        print_level = MadNLP.ERROR,
        tol = tol,
        max_iter = max_iter,
        max_wall_time = max_wall,
        bound_relax_factor = bound_relax,
        bound_push = warm ? 1e-6 : 1e-2,
        bound_fac = warm ? 1e-6 : 1e-2,
        dual_initialized = warm,
        opts...,
    )
    if is_gpu
        CUDA.synchronize()
    end
    t2 = time_ns()
    r = MadNLP.solve!(s)
    if is_gpu
        CUDA.synchronize()
    end
    t3 = time_ns()
    k = MadNLP.get_kkt(s)
    backend_str = string(nameof(typeof(k)), "/", replace(MadNLP.introduce(k.linear_solver), r"\s+" => "_"))
    sol = Array(r.solution)
    mul = Array(r.multipliers)
    z = Array(r.multipliers_U) .- Array(r.multipliers_L)
    open("output.bin", "w") do io
        write(io, sol, mul, z)
    end
    vram_free_mb = is_gpu ? round(CUDA.free_memory() / 1e6; digits = 1) : -1.0
    println("DONE ", join((
        backend_str, r.status, r.iter, r.objective, r.primal_feas, r.dual_feas,
        (t1 - t0) / 1e6, (t2 - t1) / 1e6, (t3 - t2) / 1e6, r.counters.restoration_cnt, vram_free_mb,
    ), " "))
end

gpu_name = CUDA.functional() ? replace(CUDA.name(CUDA.device()), r"\s+" => "_") : "NO_GPU"
println("READY ", VERSION, " ", pkgversion(ExaModelsPower), " ", pkgversion(MadNLP), " CUDSS=", CUDSS.version(), " MKL=", Pardiso.mkl_is_available(), " GPU=", gpu_name, " NOVABOX=1")
flush(stdout)

for line in eachline(stdin)
    cmd = strip(line)
    isempty(cmd) && continue
    cmd == "quit" && break
    try
        if cmd == "gc"
            run_gc()
        else
            parts = split(cmd)
            arm = parts[1]
            warm = parts[2] == "1"
            tol = length(parts) >= 3 ? parse(Float64, parts[3]) : 1e-8
            max_iter = length(parts) >= 4 ? parse(Int, parts[4]) : 250
            max_wall = length(parts) >= 5 ? parse(Float64, parts[5]) : 60.0
            bound_relax = length(parts) >= 6 ? parse(Float64, parts[6]) : 0.0
            run_solve(arm, warm, tol, max_iter, max_wall, bound_relax)
        end
    catch err
        msg = replace(sprint(showerror, err), r"[\r\n]+" => " ")
        showerror(stderr, err, catch_backtrace())
        println(stderr)
        println("ERR ", msg)
    end
    flush(stdout)
end
