#!/usr/bin/env julia
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
Pkg.instantiate()

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using NoisyReach, Random, Statistics, LinearAlgebra

const SIGMA_EDGE = 0.30
const SIGMA_CLOUD = SIGMA_EDGE
const H = 100
const N = 200
const x0_value = 10.0

function simulate_with_pattern_nohold(sys, H, x0, K_gen, pattern, K)
  # Similar to simulate_with_pattern but does not enforce hold on misses.
  x = Vector{Vector{Float64}}(undef, H + 1)
  u = Vector{Vector{Float64}}(undef, H)
  cloud_calls = Vector{Bool}(undef, H)

  x[1] = x0
  # advance shared pattern index by calling reset_cloud_state! before calling
  reset_cloud_state!(pattern)
  for k in 1:H
    call_flag = should_call_cloud()
    cloud_calls[k] = call_flag
    # K_gen here is expected to ignore call_flag and return fresh gains
    tmp = -K_gen(K) * x[k]
    u_k = isa(tmp, AbstractVector) ? tmp : [tmp]
    if any(ismissing.(u_k))
      u[k] = k == 1 ? zeros(size(u_k)) : u[k-1]
    else
      u[k] = u_k
    end
    x[k+1] = sys.A * x[k] + sys.B * u[k]
  end
  return x, u, cloud_calls
end

function run_trial(seed::Int)
  Random.seed!(seed)
  sys = benchmarks[:F1]
  hd = 0.02
  Dcₑ = 0.005
  Dcₔ = 0.04
  α = 0.5
  _sys, K = synthesize(sys, hd, Dcₑ, Dcₔ, α)
  x0 = fill(x0_value, size(_sys.A, 1))

  # random50 pattern
  Random.seed!(seed)
  pattern = [rand() < 0.5 for _ in 1:H]

  # 1) pattern with hold (existing behavior)
  reset_cloud_state!(pattern)
  K_wrapper = function(Kmat, rest...)
    call_flag = isempty(rest) ? true : rest[1]
    return K_uncertain_with_pattern_flag(Kmat, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
  end
  x_h, u_h, calls_h = simulate_with_pattern(_sys, H, x0, K_wrapper, pattern, K)

  # 2) pattern no-hold: always generate fresh cloud gains (use K_uncertain with edge sigma for both rows)
  K_gen_fresh = Kmat -> K_uncertain(Kmat, SIGMA_EDGE, SIGMA_EDGE, 0.0, 0.0)
  x_nh, u_nh, calls_nh = simulate_with_pattern_nohold(_sys, H, x0, K_gen_fresh, pattern, K)

  # 3) always baseline (edge computes both rows) -- reuse K_gen_fresh and simulate
  x_a, u_a = simulate(_sys, H, x0, K_gen_fresh, K)

  # metrics: final norm, applied cloud variance, total calls, max consec misses
  function metrics_from(u, calls)
    cloud_series = [uk[2] for uk in u]
    var_cloud = var(cloud_series)
    total_calls = count(identity, calls)
    max_consec = begin
      m = 0; cur = 0
      for c in calls
        if !c
          cur += 1; m = max(m, cur)
        else
          cur = 0
        end
      end
      m
    end
    return var_cloud, total_calls, max_consec
  end

  final_h = norm(x_h[end])
  var_h, calls_h_n, maxmiss_h = metrics_from(u_h, calls_h)

  final_nh = norm(x_nh[end])
  var_nh, calls_nh_n, maxmiss_nh = metrics_from(u_nh, calls_nh)

  final_a = norm(x_a[end])
  # build dummy calls for always (all true)
  calls_a = [true for _ in 1:H]
  var_a, calls_a_n, maxmiss_a = metrics_from(u_a, calls_a)

  return (seed=seed,
          final_hold=final_h, var_hold=var_h, total_calls_hold=calls_h_n, maxmiss_hold=maxmiss_h,
          final_nohold=final_nh, var_nohold=var_nh, total_calls_nohold=calls_nh_n, maxmiss_nohold=maxmiss_nh,
          final_always=final_a, var_always=var_a)
end

results = Vector{Any}()
for t in 1:N
  seed = 20251012 + t
  push!(results, run_trial(seed))
end

out = joinpath(@__DIR__, "hold_nohold_random50.csv")
open(out, "w") do io
  println(io, "seed,final_hold,var_hold,total_calls_hold,maxmiss_hold,final_nohold,var_nohold,total_calls_nohold,maxmiss_nohold,final_always,var_always")
  for r in results
    println(io, "$(r.seed),$(r.final_hold),$(r.var_hold),$(r.total_calls_hold),$(r.maxmiss_hold),$(r.final_nohold),$(r.var_nohold),$(r.total_calls_nohold),$(r.maxmiss_nohold),$(r.final_always),$(r.var_always)")
  end
end

println("Wrote diagnostics to $out")

# summaries
finals_hold = [r.final_hold for r in results]
finals_nohold = [r.final_nohold for r in results]
finals_always = [r.final_always for r in results]
vars_hold = [r.var_hold for r in results]
vars_nohold = [r.var_nohold for r in results]
vars_always = [r.var_always for r in results]

println("final (mean ± std): hold=$(mean(finals_hold)) ± $(std(finals_hold)), nohold=$(mean(finals_nohold)) ± $(std(finals_nohold)), always=$(mean(finals_always)) ± $(std(finals_always))")
println("var cloud (mean): hold=$(mean(vars_hold)), nohold=$(mean(vars_nohold)), always=$(mean(vars_always))")
println("mean(final_hold - final_nohold) = $(mean(finals_hold .- finals_nohold))")
println("mean(var_hold - var_nohold) = $(mean(vars_hold .- vars_nohold))")
#!/usr/bin/env julia
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
Pkg.instantiate()

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using NoisyReach, Random, Statistics, LinearAlgebra

const SIGMA_EDGE = 0.30
const SIGMA_CLOUD = SIGMA_EDGE
const H = 100
const N = 200
const x0_value = 10.0

function simulate_with_pattern_no_enforce(sys, H, x0, K, pattern, Kmat)
  # Similar to simulate_with_pattern but does NOT enforce held cloud input
  reset_cloud_state!(pattern)
  x = Vector{Vector{Float64}}(undef, H + 1)
  u = Vector{Vector{Float64}}(undef, H)
  cloud_calls = Vector{Bool}(undef, H)

  x[1] = x0
  for k in 1:H
    call_flag = should_call_cloud()
    cloud_calls[k] = call_flag
    u_k = let
      tmp = try
        -K(Kmat, call_flag) * x[k]
      catch err
        # fallback
        -K(Kmat) * x[k]
      end
      isa(tmp, AbstractVector) ? tmp : [tmp]
    end
    if any(ismissing.(u_k))
      u[k] = k == 1 ? zeros(size(u_k)) : u[k-1]
    else
      # Do NOT enforce held cloud input here; accept returned u_k
      u[k] = u_k
    end
    x[k+1] = sys.A * x[k] + sys.B * u[k]
  end
  return x, u, cloud_calls
end

function run_compare(seed::Int)
  Random.seed!(seed)
  sys = benchmarks[:F1]
  hd = 0.02
  Dcₑ = 0.005
  Dcₔ = 0.04
  α = 0.5
  _sys, K = synthesize(sys, hd, Dcₑ, Dcₔ, α)
  x0 = fill(x0_value, size(_sys.A, 1))

  # prepare random50 pattern
  Random.seed!(seed)
  pattern = [rand() < 0.5 for _ in 1:H]

  # 1) pattern with hold (current behavior)
  reset_cloud_state!(pattern)
  K_wrapper_hold = function(Kmat, rest...)
    call_flag = isempty(rest) ? true : rest[1]
    return K_uncertain_with_pattern_flag(Kmat, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
  end
  xh, uh, calls_h = simulate_with_pattern(_sys, H, x0, K_wrapper_hold, pattern, K)

  # 2) pattern but NO hold: wrapper returns fresh cloud input on misses and simulate_no_enforce accepts it
  reset_cloud_state!(pattern)
  K_wrapper_nohold = function(Kmat, rest...)
    call_flag = isempty(rest) ? true : rest[1]
    if call_flag
      # when called, use the pattern-aware generator (also updates prev_cloud_input but irrelevant)
      return K_uncertain_with_pattern_flag(Kmat, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, true)
    else
      # when missed, return fresh cloud input (no hold) using K_uncertain
      return K_uncertain(Kmat, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0)
    end
  end
  xn, un, calls_n = simulate_with_pattern_no_enforce(_sys, H, x0, K_wrapper_nohold, pattern, K)

  # 3) always baseline (edge computes both channels each step)
  K_gen = Kmat -> K_uncertain(Kmat, SIGMA_EDGE, SIGMA_EDGE, 0.0, 0.0)
  xa, ua = simulate(_sys, H, x0, K_gen, K)

  # metrics
  final_h = norm(xh[end])
  final_n = norm(xn[end])
  final_a = norm(xa[end])

  var_h = length(uh) > 0 && length(uh[1]) >= 2 ? var([u[2] for u in uh]) : 0.0
  var_n = length(un) > 0 && length(un[1]) >= 2 ? var([u[2] for u in un]) : 0.0
  var_a = length(ua) > 0 && length(ua[1]) >= 2 ? var([u[2] for u in ua]) : 0.0

  maxmiss = begin
    m = 0; cur = 0
    for c in calls_h
      if !c
        cur += 1; m = max(m, cur)
      else
        cur = 0
      end
    end
    m
  end

  return (seed=seed, final_h=final_h, final_n=final_n, final_a=final_a,
          var_h=var_h, var_n=var_n, var_a=var_a, maxmiss=maxmiss)
end

results = Vector{NamedTuple}(undef, N)
for t in 1:N
  seed = 20250922 + t
  results[t] = run_compare(seed)
end

# Summaries
fh = [r.final_h for r in results]
fn = [r.final_n for r in results]
fa = [r.final_a for r in results]
vh = [r.var_h for r in results]
vn = [r.var_n for r in results]
va = [r.var_a for r in results]
mm = [r.maxmiss for r in results]

println("mean final (hold) = $(mean(fh)) ± $(std(fh))")
println("mean final (nohold) = $(mean(fn)) ± $(std(fn))")
println("mean final (always) = $(mean(fa)) ± $(std(fa))")

println("mean var applied cloud (hold) = $(mean(vh)) ± $(std(vh))")
println("mean var applied cloud (nohold) = $(mean(vn)) ± $(std(vn))")
println("mean var applied cloud (always) = $(mean(va)) ± $(std(va))")

println("mean(max consecutive misses) = $(mean(mm)) ± $(std(mm))")

println("Paired mean(final_h - final_n) = $(mean(fh .- fn)) ± $(std(fh .- fn))")
println("Paired mean(var_n - var_h) = $(mean(vn .- vh)) ± $(std(vn .- vh))")

println("Corr(final_h - final_n, var_n - var_h) = ", cor(fh .- fn, vn .- vh))
