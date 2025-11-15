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
const BASE_SEED = 200_000_000
const BETA = 1.0
const TARGET_MIN = 0.60
const TARGET_MAX = 0.65
const KAPPA_LOG = 0.02
const LAMBDA_EXP = 0.20

sys = benchmarks[:F1]
_sys, Kmat = synthesize(sys, hd, Dc_e, Dc_c, 0.0)
x0 = fill(1000.0, size(_sys.A, 1))
K_nom = K -> K_certain(K)
x_oracle, _ = simulate(_sys, H, x0, K_nom, Kmat)
x1_ideal = [state[1] for state in x_oracle]

function pattern_K_wrapper(Km, call_flag)
  return K_uncertain_with_pattern_flag(Km, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
end

function run_adaptive_trigger(prob_fn, label, max_miss::Union{Int, Nothing})
  call_rates = zeros(N)
  for trial in 1:N
    rng = MersenneTwister(BASE_SEED + trial)
    step = Ref(0)
    miss = Ref(0)
    trigger_fn = (x, Km) -> begin
      step[] += 1
      d = abs(x[1] - x1_ideal[step[]])
      if max_miss !== nothing && miss[] >= max_miss
        miss[] = 0
        return true
      end
      p = clamp(prob_fn(d), 0.0, 1.0)
      if rand(rng) < p
        miss[] = 0
        return true
      else
        miss[] += 1
        return false
      end
    end
    _, _, calls = NoisyReach.simulate_with_trigger(_sys, H, x0, pattern_K_wrapper, trigger_fn, Kmat)
    call_rates[trial] = sum(Int.(calls)) / H
  end
  println(@sprintf("%s → mean util=%.4f std=%.4f", label, mean(call_rates), std(call_rates)))
  return mean(call_rates), std(call_rates)
end

function logistic_prob(d, κ)
  return 1 / (1 + exp(-κ * (d - BETA)))
end

function exponential_prob(d, λ)
  return 1 - exp(-λ * max(d - BETA, 0))
end

logistic_vals = [0.01, 0.02, 0.03, 0.04, 0.05, 0.08, 0.1]
exponential_vals = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]

println("Sweeping logistic kappa values (beta=$(BETA)):")
for κ in logistic_vals
  mean_util, std_util = run_adaptive_trigger(d -> logistic_prob(d, κ), @sprintf("logistic κ=%.3f", κ), nothing)
end

println("\nSweeping exponential lambda values (beta=$(BETA)):")
for λ in exponential_vals
  run_adaptive_trigger(d -> exponential_prob(d, λ), @sprintf("exponential λ=%.3f", λ), nothing)
end

println("\nAdaptive triggers with max miss enforcement:")
run_adaptive_trigger(d -> logistic_prob(d, KAPPA_LOG), @sprintf("logistic κ=%.3f mm1", KAPPA_LOG), 1)
run_adaptive_trigger(d -> logistic_prob(d, KAPPA_LOG), @sprintf("logistic κ=%.3f mm2", KAPPA_LOG), 2)
run_adaptive_trigger(d -> exponential_prob(d, LAMBDA_EXP), @sprintf("exponential λ=%.3f mm1", LAMBDA_EXP), 1)
run_adaptive_trigger(d -> exponential_prob(d, LAMBDA_EXP), @sprintf("exponential λ=%.3f mm2", LAMBDA_EXP), 2)
