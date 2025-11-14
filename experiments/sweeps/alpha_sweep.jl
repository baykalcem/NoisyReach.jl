#!/usr/bin/env julia
using Pkg
Pkg.activate(joinpath(@__DIR__, "..", ".."))
try
  Pkg.instantiate()
catch
end

push!(LOAD_PATH, joinpath(@__DIR__, "..", "..", "src"))
using NoisyReach, Random, Statistics, LinearAlgebra, Printf

const HORIZON = 30
const ALPHA_STEPS = 21
const ALPHAS = range(0.0, stop=1.0, length=ALPHA_STEPS)
const N_TRIALS = 60
const PATTERN_PROB = 0.5
const SEED_BASE = 600000
const X0_VALUE = 1000.0
const HD = 0.02
const Dc_e = 0.005
const Dc_c = 0.04
const SIGMA_EDGE = 0.30
const SIGMA_CLOUD = 0.10
const OUTPUT_PATH = joinpath(@__DIR__, "alpha_sweep.csv")

function random_pattern(seed::Int)
  rng = MersenneTwister(seed)
  [rand(rng) < PATTERN_PROB for _ in 1:HORIZON]
end

function evaluate_alpha(alpha::Float64)
  sys = benchmarks[:F1]
  _sys, Kmat = synthesize(sys, HD, Dc_e, Dc_c, alpha)
  finals = Float64[]
  for trial in 1:N_TRIALS
    patt = random_pattern(SEED_BASE + trial)
    reset_cloud_state!(patt)
    K_wrapper = function(Km, rest...)
      call_flag = isempty(rest) ? true : rest[1]
      return K_uncertain_with_pattern_flag(Km, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
    end
    x0 = fill(X0_VALUE, size(_sys.A, 1))
    x_p, _, _ = simulate_with_pattern(_sys, HORIZON, x0, K_wrapper, patt, Kmat)
    push!(finals, norm(x_p[end]))
  end
  return finals
end

results = Vector{NamedTuple{(:alpha, :mean_final, :std_final), Tuple{Float64, Float64, Float64}}}()
for α in ALPHAS
  finals = evaluate_alpha(α)
  mn = mean(finals)
  st = std(finals)
  println(@sprintf("α=%.2f → mean_final=%.4f ± %.4f", α, mn, st))
  push!(results, (alpha=α, mean_final=mn, std_final=st))
end

open(OUTPUT_PATH, "w") do io
  println(io, "alpha,mean_final,std_final")
  for r in results
    println(io, @sprintf("%.2f,%.6f,%.6f", r.alpha, r.mean_final, r.std_final))
  end
end

mean_vals = [r.mean_final for r in results]
best_idx = argmin(mean_vals)
best = results[best_idx]
@printf("Best α=%.2f (mean_final=%.6f std=%.6f)\n", best.alpha, best.mean_final, best.std_final)
println("Wrote results to $(OUTPUT_PATH)")
