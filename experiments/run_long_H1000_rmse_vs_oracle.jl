#!/usr/bin/env julia
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
try Pkg.instantiate() catch end

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using NoisyReach, Random, Statistics, LinearAlgebra, Printf

# Settings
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

# metrics
function per_state_rmse_matrix(X)
  # X: states x time
  rmse_per_state = sqrt.(mean(X .^ 2; dims=2))
  return vec(rmse_per_state)
end

function flattened_rmse(X)
  return sqrt(mean(X .^ 2))
end

modes_list = ["all_cloud", "all_edge", "hybrid", "cr_p0.6_mm1", "cr_p0.6_mm3", "prob_cr_p0.6"]

# storage: Dict mode => Vector of per-trial metrics (tuples)
results = Dict{String, Vector{Tuple{Float64,Float64,Float64,Float64}}}()
for m in modes_list
  results[m] = Float64[]
end

for t in 1:N
  seed = 12_000_000 + t
  Random.seed!(seed)
  sys = benchmarks[:F1]
  _sys, Kmat = synthesize(sys, hd, Dc_e, Dc_c, 0.0)
  x0 = fill(1000.0, size(_sys.A,1))

  # oracle baseline
  K_oracle = K -> K_certain(K)
  x_oracle, _ = simulate(_sys, H, x0, K_oracle, Kmat)
  X_or = hcat(x_oracle...)

  # helper to compute metrics vs oracle for a trajectory x_traj
  function metrics_vs_oracle(x_traj)
    X = hcat(x_traj...)
    # per-state RMSE of difference
    E = X - X_or
    rmse_per_state = per_state_rmse_matrix(E)
    mean_per_state = mean(rmse_per_state)
    flat = flattened_rmse(E)
    # normalized by mean(abs(x0))
    norm_factor = mean(abs.(x0))
    return mean_per_state, flat, mean_per_state / max(norm_factor, eps()), flat / max(norm_factor, eps())
  end

  # all_cloud
  K_ac = K -> K_uncertain(K, SIGMA_CLOUD, SIGMA_CLOUD, 0.0, 0.0)
  x_ac, _ = simulate(_sys, H, x0, K_ac, Kmat)
  push!(results["all_cloud"], metrics_vs_oracle(x_ac))

  # all_edge
  K_ae = K -> K_uncertain(K, SIGMA_EDGE, SIGMA_EDGE, 0.0, 0.0)
  x_ae, _ = simulate(_sys, H, x0, K_ae, Kmat)
  push!(results["all_edge"], metrics_vs_oracle(x_ae))

  # hybrid
  K_h = K -> K_uncertain(K, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0)
  x_h, _ = simulate(_sys, H, x0, K_h, Kmat)
  push!(results["hybrid"], metrics_vs_oracle(x_h))

  # cr mm1
  patt1 = gen_cr_pattern(0.6, 1, H, MersenneTwister(seed + 1000))
  reset_cloud_state!(patt1)
  K_wrapper = (Km, rest...) -> begin
    call_flag = isempty(rest) ? true : rest[1]
    return K_uncertain_with_pattern_flag(Km, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
  end
  x_p1, _, _ = simulate_with_pattern(_sys, H, x0, K_wrapper, patt1, Kmat)
  push!(results["cr_p0.6_mm1"], metrics_vs_oracle(x_p1))

  # cr mm3
  patt3 = gen_cr_pattern(0.6, 3, H, MersenneTwister(seed + 2000))
  reset_cloud_state!(patt3)
  x_p3, _, _ = simulate_with_pattern(_sys, H, x0, K_wrapper, patt3, Kmat)
  push!(results["cr_p0.6_mm3"], metrics_vs_oracle(x_p3))

  # prob cr
  patt_prob = gen_cr_pattern(0.6, nothing, H, MersenneTwister(seed + 3000))
  reset_cloud_state!(patt_prob)
  x_pp, _, _ = simulate_with_pattern(_sys, H, x0, K_wrapper, patt_prob, Kmat)
  push!(results["prob_cr_p0.6"], metrics_vs_oracle(x_pp))
end

# write summary CSV
out = joinpath(@__DIR__, "long_run_rmse_vs_oracle.csv")
open(out, "w") do io
  println(io, "mode,mean_perstate_rmse,sd_perstate_rmse,mean_flat_rmse,sd_flat_rmse,mean_perstate_rmse_norm,sd_perstate_rmse_norm,mean_flat_rmse_norm,sd_flat_rmse_norm")
  for (m, arr) in results
    arrmat = reduce(vcat, [[x[1], x[2], x[3], x[4]]' for x in arr])
    mean_vals = mean(arrmat; dims=1)
    sd_vals = std(arrmat; dims=1)
    println(io, @sprintf("%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f", m, mean_vals[1], sd_vals[1], mean_vals[2], sd_vals[2], mean_vals[3], sd_vals[3], mean_vals[4], sd_vals[4]))
  end
end
println("Wrote $out")

for (m, arr) in results
  arrmat = reduce(vcat, [[x[1], x[2], x[3], x[4]]' for x in arr])
  mean_vals = mean(arrmat; dims=1)
  sd_vals = std(arrmat; dims=1)
  println(@sprintf("%s: perstate_mean=%.6f perstate_sd=%.6f flat_mean=%.6f flat_sd=%.6f norm_perstate=%.6f norm_flat=%.6f", m, mean_vals[1], sd_vals[1], mean_vals[2], sd_vals[2], mean_vals[3], mean_vals[4]))
end

