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

# compute RMSE over time for each state vs oracle X_or (states x time)
function rmse_per_state_vs_oracle(X_mode, X_or)
  E = X_mode - X_or
  rmse_per_state = sqrt.(mean(E .^ 2; dims=2))
  return vec(rmse_per_state)
end

modes = ["all_cloud", "all_edge", "hybrid", "cr_p0.6_mm1", "cr_p0.6_mm3", "prob_cr_p0.6"]
# store per-trial rmse for first state
results = Dict(m => Float64[] for m in modes)

for t in 1:N
  seed = 12_000_000 + t
  Random.seed!(seed)
  sys = benchmarks[:F1]
  _sys, Kmat = synthesize(sys, hd, Dc_e, Dc_c, 0.0)
  x0 = fill(1000.0, size(_sys.A,1))

  # oracle
  K_oracle = K -> K_certain(K)
  x_oracle, _ = simulate(_sys, H, x0, K_oracle, Kmat)
  X_or = hcat(x_oracle...)

  # all_cloud
  K_ac = K -> K_uncertain(K, SIGMA_CLOUD, SIGMA_CLOUD, 0.0, 0.0)
  x_ac, _ = simulate(_sys, H, x0, K_ac, Kmat)
  push!(results["all_cloud"], rmse_per_state_vs_oracle(hcat(x_ac...), X_or)[1])

  # all_edge
  K_ae = K -> K_uncertain(K, SIGMA_EDGE, SIGMA_EDGE, 0.0, 0.0)
  x_ae, _ = simulate(_sys, H, x0, K_ae, Kmat)
  push!(results["all_edge"], rmse_per_state_vs_oracle(hcat(x_ae...), X_or)[1])

  # hybrid
  K_h = K -> K_uncertain(K, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0)
  x_h, _ = simulate(_sys, H, x0, K_h, Kmat)
  push!(results["hybrid"], rmse_per_state_vs_oracle(hcat(x_h...), X_or)[1])

  # cr mm1
  patt1 = gen_cr_pattern(0.6, 1, H, MersenneTwister(seed + 1000))
  reset_cloud_state!(patt1)
  K_wrapper = (Km, rest...) -> begin
    call_flag = isempty(rest) ? true : rest[1]
    return K_uncertain_with_pattern_flag(Km, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
  end
  x_p1, _, _ = simulate_with_pattern(_sys, H, x0, K_wrapper, patt1, Kmat)
  push!(results["cr_p0.6_mm1"], rmse_per_state_vs_oracle(hcat(x_p1...), X_or)[1])

  # cr mm3
  patt3 = gen_cr_pattern(0.6, 3, H, MersenneTwister(seed + 2000))
  reset_cloud_state!(patt3)
  x_p3, _, _ = simulate_with_pattern(_sys, H, x0, K_wrapper, patt3, Kmat)
  push!(results["cr_p0.6_mm3"], rmse_per_state_vs_oracle(hcat(x_p3...), X_or)[1])

  # prob cr
  patt_prob = gen_cr_pattern(0.6, nothing, H, MersenneTwister(seed + 3000))
  reset_cloud_state!(patt_prob)
  x_pp, _, _ = simulate_with_pattern(_sys, H, x0, K_wrapper, patt_prob, Kmat)
  push!(results["prob_cr_p0.6"], rmse_per_state_vs_oracle(hcat(x_pp...), X_or)[1])
end

# write CSV with mean,std per mode for first state RMSE
out = joinpath(@__DIR__, "long_run_rmse_vs_oracle_firststate.csv")
open(out, "w") do io
  println(io, "mode,mean_rmse_state1,std_rmse_state1,min_rmse_state1,max_rmse_state1")
  for (m, arr) in results
    println(io, @sprintf("%s,%.6f,%.6f,%.6f,%.6f", m, mean(arr), std(arr), minimum(arr), maximum(arr)))
  end
end
println("Wrote $out")
for (m, arr) in results
  println(@sprintf("%s: mean=%.6f std=%.6f min=%.6f max=%.6f", m, mean(arr), std(arr), minimum(arr), maximum(arr)))
end
