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
const TRIALS = 10_000
const P_CALL = 0.6
const BASE_SEED = 90_000_000
const BETA = 1.0
const KAPPA = 0.02
const LAMBDA = 0.20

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

function run_random(mode_name::String, max_miss::Union{Int, Nothing})
  rmse_vals = zeros(TRIALS)
  for trial in 1:TRIALS
    rng = MersenneTwister(BASE_SEED + trial)
    patt = gen_cr_pattern(P_CALL, max_miss, H, rng)
    x_traj, _, _ = NoisyReach.simulate_with_pattern(_sys, H, x0, pattern_K_wrapper, patt, Kmat)
    rmse_vals[trial] = rmse_from_traj(x_traj)
  end
  return rmse_vals
end

function run_trigger(theta::Float64)
  rmse_vals = zeros(TRIALS)
  for trial in 1:TRIALS
    rng = MersenneTwister(BASE_SEED + TRIALS + trial)
    trigger_fn = (x, Km) -> abs((-K_uncertain(Km, SIGMA_EDGE, SIGMA_EDGE, 0.0, 0.0)*x)[1] - (-K_nom(Km)*x)[1]) > theta
    x_traj, _, _ = NoisyReach.simulate_with_trigger(_sys, H, x0, pattern_K_wrapper, trigger_fn, Kmat)
    rmse_vals[trial] = rmse_from_traj(x_traj)
  end
  return rmse_vals
end

function logistic_prob(d)
  return 1 / (1 + exp(-KAPPA * (d - BETA)))
end

function exponential_prob(d)
  return 1 - exp(-LAMBDA * max(d - BETA, 0))
end

function run_adaptive(label::String, prob_fn; max_miss::Union{Int, Nothing}=nothing)
  rmse_vals = zeros(TRIALS)
  for trial in 1:TRIALS
    rng = MersenneTwister(BASE_SEED + 2*TRIALS + trial)
    step = Ref(0)
    miss = Ref(0)
    trigger_fn = (x, Km) -> begin
      step[] += 1
      if max_miss !== nothing && miss[] >= max_miss
        miss[] = 0
        return true
      end
      d = abs(x[1] - x1_ref[step[]])
      p = clamp(prob_fn(d), 0.0, 1.0)
      return rand(rng) < p
    end
    x_traj, _, _ = NoisyReach.simulate_with_trigger(_sys, H, x0, pattern_K_wrapper, trigger_fn, Kmat)
    rmse_vals[trial] = rmse_from_traj(x_traj)
  end
  return rmse_vals
end

function run_hybrid()
  rmse_vals = zeros(TRIALS)
  for trial in 1:TRIALS
    rng = MersenneTwister(BASE_SEED + 3*TRIALS + trial)
    x_traj, _ = simulate(_sys, H, x0, (Km) -> K_uncertain(Km, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0), Kmat)
    rmse_vals[trial] = rmse_from_traj(x_traj)
  end
  return rmse_vals
end

modes = [
  ("Random 0.6", run_random("Random 0.6", nothing)),
  ("Random 0.6 MM1", run_random("Random 0.6 MM1", 1)),
  ("Random 0.6 MM2", run_random("Random 0.6 MM2", 2)),
  ("Threshold θ=1.6", run_trigger(1.6)),
  ("Logistic κ=0.02", run_adaptive("logistic", logistic_prob)),
  ("Exponential λ=0.20", run_adaptive("exponential", exponential_prob)),
  ("Logistic κ=0.02 MM2", run_adaptive("logistic_mm2", logistic_prob; max_miss=2)),
  ("Exponential λ=0.20 MM2", run_adaptive("exponential_mm2", exponential_prob; max_miss=2)),
  ("Hybrid (edge+cloud)", run_hybrid()),
]

println("mode,mean_rmse,std_rmse,min_rmse,max_rmse")
for (name, values) in modes
  println(@sprintf("%s,%.4f,%.4f,%.4f,%.4f", name, mean(values), std(values), minimum(values), maximum(values)))
end
