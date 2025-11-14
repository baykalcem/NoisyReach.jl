#!/usr/bin/env julia
using Pkg
Pkg.activate(joinpath(@__DIR__, "..", ".."))
try
  Pkg.instantiate()
catch
end

push!(LOAD_PATH, joinpath(@__DIR__, "..", "..", "src"))
using NoisyReach, Random, Statistics, LinearAlgebra, Printf

const SIGMA_EDGE = 0.70
const SIGMA_CLOUD = 0.30
const Dc_e = 0.005
const Dc_c = 0.015
const hd = 0.02
const H = Int(round(1.5 / hd))
const N = 10_000
const BASE_SEED = 100_000_000

function pattern_K_wrapper(Km, call_flag)
  return K_uncertain_with_pattern_flag(Km, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
end

sys = benchmarks[:F1]
_sys, Kmat = synthesize(sys, hd, Dc_e, Dc_c, 0.0)
x0 = fill(1000.0, size(_sys.A, 1))
K_oracle = K -> K_certain(K)
x_oracle, _ = simulate(_sys, H, x0, K_oracle, Kmat)
x1_ideal = [state[1] for state in x_oracle]

const PATTERNS = [
  ("alternating_1on1off", [((i - 1) % 2) == 0 for i in 1:H]),
  ("burst_2on_2off", [((i - 1) % 4) < 2 for i in 1:H]),
]

function rmse_from_pattern(pattern::Vector{Bool}, seed_offset::Int)
  rmse_vals = zeros(N)
  for trial in 1:N
    seed = BASE_SEED + seed_offset + trial
    Random.seed!(seed)
    reset_cloud_state!(pattern)
    x_traj, _, _ = NoisyReach.simulate_with_pattern(_sys, H, x0, pattern_K_wrapper, pattern, Kmat)
    x1_vals = [state[1] for state in x_traj]
    rmse_vals[trial] = sqrt(mean((x1_vals .- x1_ideal) .^ 2))
  end
  return (
    mean = mean(rmse_vals),
    std = std(rmse_vals),
    min = minimum(rmse_vals),
    max = maximum(rmse_vals),
  )
end

for (idx, (name, patt)) in enumerate(PATTERNS)
  stats = rmse_from_pattern(patt, idx * 5_000)
  println(@sprintf("%s → mean=%.4f std=%.4f min=%.4f max=%.4f", name, stats.mean, stats.std, stats.min, stats.max))
end
