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
const BASE_SEED = 220_000_000
const BETA = 1.0
const KAPPA = 0.02
const LAMBDA = 0.20

sys = benchmarks[:F1]
_sys, Kmat = synthesize(sys, hd, Dc_e, Dc_c, 0.0)
x0 = fill(1000.0, size(_sys.A, 1))
K_nom = K -> K_certain(K)
ref_traj, _ = simulate(_sys, H, x0, K_nom, Kmat)
x1_ref = [state[1] for state in ref_traj]

function pattern_K_wrapper(Km, call_flag)
  return K_uncertain_with_pattern_flag(Km, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
end

function rmse_from_traj(traj)
  x1_vals = [state[1] for state in traj]
  return sqrt(mean((x1_vals .- x1_ref) .^ 2))
end

function logistic_prob(d)
  return 1 / (1 + exp(-KAPPA * (d - BETA)))
end

function exponential_prob(d)
  return 1 - exp(-LAMBDA * max(d - BETA, 0))
end

function run_trigger(prob_fn, label)
  rmse_vals = zeros(N)
  for trial in 1:N
    rng = MersenneTwister(BASE_SEED + trial)
    step = Ref(0)
    trigger_fn = (x, Km) -> begin
      step[] += 1
      d = abs(x[1] - x1_ref[step[]])
      p = clamp(prob_fn(d), 0.0, 1.0)
      return rand(rng) < p
    end
    x_traj, _, _ = NoisyReach.simulate_with_trigger(_sys, H, x0, pattern_K_wrapper, trigger_fn, Kmat)
    rmse_vals[trial] = rmse_from_traj(x_traj)
  end
  return (
    mean = mean(rmse_vals),
    std = std(rmse_vals),
    min = minimum(rmse_vals),
    max = maximum(rmse_vals),
  )
end

stats_logistic = run_trigger(logistic_prob, "logistic")
stats_exponential = run_trigger(exponential_prob, "exponential")
println(@sprintf("logistic κ=%.3f → mean=%.4f std=%.4f min=%.4f max=%.4f", KAPPA, stats_logistic.mean, stats_logistic.std, stats_logistic.min, stats_logistic.max))
println(@sprintf("exponential λ=%.3f → mean=%.4f std=%.4f min=%.4f max=%.4f", LAMBDA, stats_exponential.mean, stats_exponential.std, stats_exponential.min, stats_exponential.max))
