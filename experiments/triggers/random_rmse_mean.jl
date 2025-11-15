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
const P_CALL = 0.6
const BASE_SEED = 90_000_000

function gen_cr_pattern(p::Float64, max_miss::Union{Int, Nothing}, H::Int, rng::AbstractRNG)
  patt = Bool[]
  miss_count = 0
  for _ in 1:H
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

function pattern_K_wrapper(Km, call_flag)
  return K_uncertain_with_pattern_flag(Km, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
end

sys = benchmarks[:F1]
_sys, Kmat = synthesize(sys, hd, Dc_e, Dc_c, 0.0)
x0 = fill(1000.0, size(_sys.A, 1))
K_nom = K -> K_certain(K)
ref_traj, _ = simulate(_sys, H, x0, K_nom, Kmat)
x1_ref = [state[1] for state in ref_traj]

function rmse_from_traj(traj)
  x1_vals = [state[1] for state in traj]
  return sqrt(mean((x1_vals .- x1_ref) .^ 2))
end

rmse_vals = zeros(N)
for trial in 1:N
  seed = BASE_SEED + trial
  Random.seed!(seed)
  patt = gen_cr_pattern(P_CALL, nothing, H, MersenneTwister(seed + 1_000))
  x_traj, _, _ = NoisyReach.simulate_with_pattern(_sys, H, x0, pattern_K_wrapper, patt, Kmat)
  rmse_vals[trial] = rmse_from_traj(x_traj)
end

println(@sprintf("Random 0.6 → mean=%.4f std=%.4f min=%.4f max=%.4f", mean(rmse_vals), std(rmse_vals), minimum(rmse_vals), maximum(rmse_vals)))
