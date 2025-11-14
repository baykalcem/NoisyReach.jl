#!/usr/bin/env julia
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
try Pkg.instantiate() catch end

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using NoisyReach, Random, Statistics, LinearAlgebra, Printf
using DelimitedFiles

# Settings requested
const SIGMA_EDGE = 0.70
const SIGMA_CLOUD = 0.30
const Dc_e = 0.005
const Dc_c = 0.015
const hd = 0.02
const H = 1000
const N = 100  # number of trials ("a few")

function gen_cr_pattern(p::Float64, max_miss::Union{Int,Nothing}, H::Int, rng::AbstractRNG)
  patt = Bool[]
  miss_count = 0
  for i in 1:H
    if max_miss !== nothing && miss_count >= max_miss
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

function rmse_traj(x_traj)
  # x_traj is Vector of state vectors length H+1; compute RMSE of ||x|| over time vs zero
  norms = [norm(x) for x in x_traj]
  return sqrt(mean(norms .^ 2))
end

modes = Dict{String,Any}()

# We'll evaluate: oracle, all_cloud, all_edge, hybrid, cr_mm1 (p=0.6 mm=1), cr_mm3 (p=0.6 mm=3), prob_cr (p=0.6, no max_miss)
patterns = Dict{
  String, Vector{Bool}
}()

for t in 1:N
  seed = 11_000_000 + t
  Random.seed!(seed)
  sys = benchmarks[:F1]
  _sys, Kmat = synthesize(sys, hd, Dc_e, Dc_c, 0.0) # alpha = 0
  x0 = fill(1000.0, size(_sys.A,1))

  # oracle
  K_oracle = K -> K_certain(K)
  x_o, _ = simulate(_sys, H, x0, K_oracle, Kmat)
  push!(get!(modes, "oracle", Float64[]), rmse_traj(x_o))

  # all_cloud
  K_ac = K -> K_uncertain(K, SIGMA_CLOUD, SIGMA_CLOUD, 0.0, 0.0)
  x_ac, _ = simulate(_sys, H, x0, K_ac, Kmat)
  push!(get!(modes, "all_cloud", Float64[]), rmse_traj(x_ac))

  # all_edge
  K_ae = K -> K_uncertain(K, SIGMA_EDGE, SIGMA_EDGE, 0.0, 0.0)
  x_ae, _ = simulate(_sys, H, x0, K_ae, Kmat)
  push!(get!(modes, "all_edge", Float64[]), rmse_traj(x_ae))

  # hybrid
  K_h = K -> K_uncertain(K, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0)
  x_h, _ = simulate(_sys, H, x0, K_h, Kmat)
  push!(get!(modes, "hybrid", Float64[]), rmse_traj(x_h))

  # constrained-random p=0.6 mm=1
  patt1 = gen_cr_pattern(0.6, 1, H, MersenneTwister(seed + 1000))
  reset_cloud_state!(patt1)
  K_wrapper = (Km, rest...) -> begin
    call_flag = isempty(rest) ? true : rest[1]
    return K_uncertain_with_pattern_flag(Km, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
  end
  x_p1, _, _ = simulate_with_pattern(_sys, H, x0, K_wrapper, patt1, Kmat)
  push!(get!(modes, "cr_p0.6_mm1", Float64[]), rmse_traj(x_p1))

  # constrained-random p=0.6 mm=3
  patt3 = gen_cr_pattern(0.6, 3, H, MersenneTwister(seed + 2000))
  reset_cloud_state!(patt3)
  x_p3, _, _ = simulate_with_pattern(_sys, H, x0, K_wrapper, patt3, Kmat)
  push!(get!(modes, "cr_p0.6_mm3", Float64[]), rmse_traj(x_p3))

  # pure probabilistic (no max_miss) p=0.6
  patt_prob = gen_cr_pattern(0.6, nothing, H, MersenneTwister(seed + 3000))
  reset_cloud_state!(patt_prob)
  x_pp, _, _ = simulate_with_pattern(_sys, H, x0, K_wrapper, patt_prob, Kmat)
  push!(get!(modes, "prob_cr_p0.6", Float64[]), rmse_traj(x_pp))
end

# Compute requested stats: RMSE mean, RMSE std, max RMSE, min RMSE
out_file = joinpath(@__DIR__, "long_run_rmse_summary.csv")
open(out_file, "w") do io
  println(io, "mode,mean_rmse,std_rmse,max_rmse,min_rmse")
  for (m, arr) in modes
    println(io, @sprintf("%s,%.6f,%.6f,%.6f,%.6f", m, mean(arr), std(arr), maximum(arr), minimum(arr)))
  end
end
println("Wrote $out_file")

for (m, arr) in modes
  println(@sprintf("%s: mean=%.6f std=%.6f max=%.6f min=%.6f", m, mean(arr), std(arr), maximum(arr), minimum(arr)))
end
