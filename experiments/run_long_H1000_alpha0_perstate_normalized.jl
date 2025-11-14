#!/usr/bin/env julia
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
try Pkg.instantiate() catch end

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using NoisyReach, Random, Statistics, LinearAlgebra, Printf
using DelimitedFiles

# Settings (same as previous long-run)
const SIGMA_EDGE = 0.70
const SIGMA_CLOUD = 0.30
const Dc_e = 0.005
const Dc_c = 0.015
const hd = 0.02
const H = 1000
const N = 100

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

function per_state_rmse_normalized(x_traj, x0)
  # X is states x time (rows = state dims, cols = timesteps)
  X = hcat(x_traj...)
  # compute RMSE per state component vs zero
  rmse_per_state = sqrt.(mean(X .^ 2; dims=2))
  # aggregate per-trial to a single scalar: mean across states
  mean_rmse = mean(rmse_per_state)
  # normalize by mean absolute initial state magnitude
  norm_factor = mean(abs.(x0))
  return mean_rmse / max(norm_factor, eps()), vec(rmse_per_state) ./ max(norm_factor, eps())
end

modes = Dict{String, Vector{Float64}}()

for t in 1:N
  seed = 12_000_000 + t
  Random.seed!(seed)
  sys = benchmarks[:F1]
  _sys, Kmat = synthesize(sys, hd, Dc_e, Dc_c, 0.0)
  x0 = fill(1000.0, size(_sys.A,1))

  # oracle
  K_oracle = K -> K_certain(K)
  x_o, _ = simulate(_sys, H, x0, K_oracle, Kmat)
  val, perstate = per_state_rmse_normalized(x_o, x0)
  push!(get!(modes, "oracle", Float64[]), val)

  # all_cloud
  K_ac = K -> K_uncertain(K, SIGMA_CLOUD, SIGMA_CLOUD, 0.0, 0.0)
  x_ac, _ = simulate(_sys, H, x0, K_ac, Kmat)
  val, perstate = per_state_rmse_normalized(x_ac, x0)
  push!(get!(modes, "all_cloud", Float64[]), val)

  # all_edge
  K_ae = K -> K_uncertain(K, SIGMA_EDGE, SIGMA_EDGE, 0.0, 0.0)
  x_ae, _ = simulate(_sys, H, x0, K_ae, Kmat)
  val, perstate = per_state_rmse_normalized(x_ae, x0)
  push!(get!(modes, "all_edge", Float64[]), val)

  # hybrid
  K_h = K -> K_uncertain(K, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0)
  x_h, _ = simulate(_sys, H, x0, K_h, Kmat)
  val, perstate = per_state_rmse_normalized(x_h, x0)
  push!(get!(modes, "hybrid", Float64[]), val)

  # cr mm1
  patt1 = gen_cr_pattern(0.6, 1, H, MersenneTwister(seed + 1000))
  reset_cloud_state!(patt1)
  K_wrapper = (Km, rest...) -> begin
    call_flag = isempty(rest) ? true : rest[1]
    return K_uncertain_with_pattern_flag(Km, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
  end
  x_p1, _, _ = simulate_with_pattern(_sys, H, x0, K_wrapper, patt1, Kmat)
  val, perstate = per_state_rmse_normalized(x_p1, x0)
  push!(get!(modes, "cr_p0.6_mm1", Float64[]), val)

  # cr mm3
  patt3 = gen_cr_pattern(0.6, 3, H, MersenneTwister(seed + 2000))
  reset_cloud_state!(patt3)
  x_p3, _, _ = simulate_with_pattern(_sys, H, x0, K_wrapper, patt3, Kmat)
  val, perstate = per_state_rmse_normalized(x_p3, x0)
  push!(get!(modes, "cr_p0.6_mm3", Float64[]), val)

  # prob cr
  patt_prob = gen_cr_pattern(0.6, nothing, H, MersenneTwister(seed + 3000))
  reset_cloud_state!(patt_prob)
  x_pp, _, _ = simulate_with_pattern(_sys, H, x0, K_wrapper, patt_prob, Kmat)
  val, perstate = per_state_rmse_normalized(x_pp, x0)
  push!(get!(modes, "prob_cr_p0.6", Float64[]), val)
end

# Save summary CSV
out_file = joinpath(@__DIR__, "long_run_perstate_rmse_normalized.csv")
open(out_file, "w") do io
  println(io, "mode,mean_rmse_norm,std_rmse_norm,max_rmse_norm,min_rmse_norm")
  for (m, arr) in modes
    println(io, @sprintf("%s,%.6f,%.6f,%.6f,%.6f", m, mean(arr), std(arr), maximum(arr), minimum(arr)))
  end
end
println("Wrote $out_file")

for (m, arr) in modes
  println(@sprintf("%s: mean=%.6f std=%.6f max=%.6f min=%.6f", m, mean(arr), std(arr), maximum(arr), minimum(arr)))
end
