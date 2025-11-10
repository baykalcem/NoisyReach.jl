#!/usr/bin/env julia
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
Pkg.instantiate()

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using NoisyReach, Random, Statistics, LinearAlgebra, Printf

const SIGMA_EDGE = 0.70
const SIGMA_CLOUD = 0.30
const H = 30
const N = 200

function gen_cr_pattern(p::Float64, max_miss::Int, H::Int, rng::AbstractRNG)
  patt = Bool[]
  miss_count = 0
  for i in 1:H
    if miss_count >= max_miss
      push!(patt, true)
      miss_count = 0
    else
      hit = rand(rng) < p
      push!(patt, hit)
      miss_count = hit ? 0 : miss_count + 1
    end
  end
  return patt
end

function gen_decay_cr_pattern(p::Float64, max_miss::Int, H::Int, rng::AbstractRNG; p_end::Float64=0.2, decay_pow::Float64=1.0)
  """Generate a constrained-random hit/miss pattern where the per-step call
  probability decays from `p` at t=1 down toward `p_end` at t=H. The decay
  shape is controlled by `decay_pow` (1.0 = linear, >1 convex, <1 concave).

  - p: initial call probability at t=1
  - p_end: minimum call probability (floor) at t=H
  - decay_pow: power controlling the decay curve
  - max_miss: maximum consecutive misses allowed (forces a hit)
  """
  @assert 0.0 <= p_end <= p <= 1.0 "p_end must be between 0 and p"
  @assert decay_pow > 0.0 "decay_pow must be positive"

  patt = Bool[]
  miss_count = 0
  for i in 1:H
    if miss_count >= max_miss
      push!(patt, true)
      miss_count = 0
      continue
    end

    # compute time-normalized t in [0,1]
    τ = (i - 1) / (H - 1 > 0 ? (H - 1) : 1)
    # decayed probability (interpolate between p and p_end using decay_pow)
    p_t = p_end + (p - p_end) * (1.0 - τ^decay_pow)
    # ensure numerical bounds
    p_t = clamp(p_t, p_end, p)

    hit = rand(rng) < p_t
    push!(patt, hit)
    miss_count = hit ? 0 : miss_count + 1
  end
  return patt
end

function run_modes_for_pattern(patt)
  finals = Dict(m => Float64[] for m in [:oracle, :all_cloud, :all_edge, :hybrid, :pattern])
  for t in 1:N
    seed = 20251012 + t
    rng = MersenneTwister(seed)
    sys = benchmarks[:F1]
    hd = 0.02; Dc_e = 0.005; Dc_c = 0.04; α = 0.5
    _sys, Kmat = synthesize(sys, hd, Dc_e, Dc_c, α)
    x0 = fill(1000.0, size(_sys.A,1))

    # oracle, no delays
    K_oracle = K -> K_certain(K)
    x_o, _ = simulate(_sys, H, x0, K_oracle, Kmat)
    push!(finals[:oracle], norm(x_o[end]))

    # all_cloud
    K_ac = K -> K_uncertain(K, SIGMA_CLOUD, SIGMA_CLOUD, 0.0, 0.0)
    x_ac, _ = simulate(_sys, H, x0, K_ac, Kmat)
    push!(finals[:all_cloud], norm(x_ac[end]))

    # all_edge
    K_ae = K -> K_uncertain(K, SIGMA_EDGE, SIGMA_EDGE, 0.0, 0.0)
    x_ae, _ = simulate(_sys, H, x0, K_ae, Kmat)
    push!(finals[:all_edge], norm(x_ae[end]))

    # hybrid (edge first, cloud fresh each step)
    K_h = K -> K_uncertain(K, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0)
    x_h, _ = simulate(_sys, H, x0, K_h, Kmat)
    push!(finals[:hybrid], norm(x_h[end]))

    # pattern (hold semantics)
    reset_cloud_state!(patt)
    K_wrapper = function(Km, rest...)
      call_flag = isempty(rest) ? true : rest[1]
      return K_uncertain_with_pattern_flag(Km, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
    end
    x_p, u_p, calls = simulate_with_pattern(_sys, H, x0, K_wrapper, patt, Kmat)
    push!(finals[:pattern], norm(x_p[end]))
  end
  return finals
end

patterns = Dict{
  String, Vector{Bool}
}()
patterns["burst_2of4"] = [((i-1) % 4) < 2 for i in 1:H]
patterns["alternating_2"] = [((i-1) % 2) == 0 for i in 1:H]
patterns["every_1"] = [true for i in 1:H]
patterns["cr_p0.60_mm1"] = gen_cr_pattern(0.60, 1, H, MersenneTwister(2025))
patterns["cr_p0.60_mm3"] = gen_cr_pattern(0.60, 3, H, MersenneTwister(2025))

all_results = Dict()
for (name, patt) in patterns
  println("Running pattern: ", name)
  res = run_modes_for_pattern(patt)
  all_results[name] = res
  println("Summary for pattern = ", name)
  for (m, arr) in res
    println(@sprintf("  %-10s: mean = %.6g ± %.6g", string(m), mean(arr), std(arr)))
  end
  println()
end

println("Paired comparisons: pattern vs baselines (mean delta = pattern - baseline; win-rate = fraction trials pattern better)")
for (name, res) in all_results
  pat = res[:pattern]
  for other in [:all_edge, :all_cloud, :hybrid]
    otherv = res[other]
    delta = pat .- otherv
    winrate = mean(delta .< 0.0)
    println(@sprintf("%s vs %-8s: mean delta = %.6g, win-rate = %.2f%%", name, string(other), mean(delta), 100*winrate))
  end
  println()
end

# pairwise pattern comparisons (pattern A vs B)
println("Pairwise pattern comparisons (mean delta = A - B, win-rate A better)")
names = collect(keys(patterns))
for i in 1:length(names)
  for j in i+1:length(names)
    A = names[i]; B = names[j]
    arrA = all_results[A][:pattern]
    arrB = all_results[B][:pattern]
    delta = arrA .- arrB
    println(@sprintf("%s vs %s: mean delta = %.6g, win-rate A better = %.2f%%", A, B, mean(delta), 100*mean(delta .< 0.0)))
  end
end

