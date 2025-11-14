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
const N = 1000
const BASE_SEED = 120_000_000

function compute_rmse_norms(Normalize::Bool)
  sys = benchmarks[:F1]
  _sys, Kmat = synthesize(sys, hd, Dc_e, Dc_c, 0.0)
  x0 = fill(1000.0, size(_sys.A, 1))
  K_nom = K -> K_certain(K)
  ref_traj, _ = simulate(_sys, H, x0, K_nom, Kmat)
  x1_ref = [state[1] for state in ref_traj]
  rmse_vals = zeros(N)
  for trial in 1:N
    seed = BASE_SEED + trial
    Random.seed!(seed)
    x_traj, _ = simulate(_sys, H, x0, (Km) -> K_uncertain(Km, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0), Kmat)
    x1_vals = [state[1] for state in x_traj]
    diff = x1_vals .- x1_ref
    if Normalize
      normed = diff ./ x1_ref
      rmse_vals[trial] = sqrt(mean(normed .^ 2))
    else
      rmse_vals[trial] = sqrt(mean(diff .^ 2))
    end
  end
  return rmse_vals
end

raw = compute_rmse_norms(false)
normed = compute_rmse_norms(true)
println("Hybrid raw RMSE → mean=$(mean(raw)), std=$(std(raw)), min=$(minimum(raw)), max=$(maximum(raw))")
println("Hybrid normalized RMSE → mean=$(mean(normed)), std=$(std(normed)), min=$(minimum(normed)), max=$(maximum(normed))")
