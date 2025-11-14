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
const N = 200
const BASE_SEED = 80_000_000
const THETA_CANDIDATES = 0.0:1.0:150.0
const TARGET_UTIL = 0.65

sys = benchmarks[:F1]
_sys, Kmat = synthesize(sys, hd, Dc_e, Dc_c, 0.0)
x0 = fill(1000.0, size(_sys.A, 1))

function call_when_x1_diff(x, Kmat, θ)
  K_nom = K_certain(Kmat)
  K_edge = K_uncertain(Kmat, SIGMA_EDGE, SIGMA_EDGE, 0.0, 0.0)
  u_edge = -K_edge * x
  u_cloud = -K_nom * x
  return abs(u_edge[1] - u_cloud[1]) >= θ
end

function pattern_K_wrapper(Km, call_flag)
  return K_uncertain_with_pattern_flag(Km, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
end

function run_trigger(theta, seed_offset)
  call_counts = zeros(Float64, N)
  for trial in 1:N
    seed = BASE_SEED + seed_offset + trial
    Random.seed!(seed)
    trigger_fn = (x, Km) -> call_when_x1_diff(x, Km, theta)
    _, _, calls = NoisyReach.simulate_with_trigger(_sys, H, x0, pattern_K_wrapper, trigger_fn, Kmat)
    call_counts[trial] = sum(Int.(calls))
  end
  pct = mean(call_counts) / H
  return pct, mean(call_counts), std(call_counts)
end

let
  best_theta = nothing
  best_diff = Inf
  best_pct = 0.0
  best_calls = (mean_calls = 0.0, std_calls = 0.0)
  for (idx, theta) in enumerate(THETA_CANDIDATES)
    pct, mean_calls, std_calls = run_trigger(theta, idx * 1000)
    diff = abs(pct - TARGET_UTIL)
    if diff < best_diff
      best_diff = diff
      best_theta = theta
      best_pct = pct
      best_calls = (mean_calls = mean_calls, std_calls = std_calls)
    end
    println(@sprintf("θ=%.1f -> calls=%.1f±%.1f (%.1f%%)", theta, mean_calls, std_calls, 100 * pct))
  end

  println(@sprintf("\nCoarse best θ=%.1f -> call rate=%.2f%% (diff=%.2f%%)", best_theta, 100 * best_pct, 100 * abs(best_pct - TARGET_UTIL)))

  refine_min = max(best_theta - 1, 0.0)
  refine_max = best_theta + 1
  refine_candidates = collect(refine_min:0.1:refine_max)
  refined_best_theta = best_theta
  refined_best_diff = best_diff
  refined_best_pct = best_pct
  refined_best_calls = best_calls
  for (idx, theta) in enumerate(refine_candidates)
    pct, mean_calls, std_calls = run_trigger(theta, (length(THETA_CANDIDATES) + idx) * 1000)
    diff = abs(pct - TARGET_UTIL)
    if diff < refined_best_diff
      refined_best_diff = diff
      refined_best_theta = theta
      refined_best_pct = pct
      refined_best_calls = (mean_calls = mean_calls, std_calls = std_calls)
    end
    println(@sprintf("refine θ=%.1f -> calls=%.1f±%.1f (%.1f%%)", theta, mean_calls, std_calls, 100 * pct))
  end

  println(@sprintf("\nRefined best θ=%.1f -> call rate=%.2f%%, calls=%.1f±%.1f",
    refined_best_theta, 100 * refined_best_pct, refined_best_calls.mean_calls, refined_best_calls.std_calls))
end
