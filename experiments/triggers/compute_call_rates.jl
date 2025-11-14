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
const H = 1000
const P_CALL = 0.6
const N = 100

function gen_cr_pattern(p, max_miss, H, rng)
  patt = Vector{Bool}(undef, H)
  miss_count = 0
  for i in 1:H
    if max_miss !== nothing && miss_count >= max_miss
      patt[i] = true
      miss_count = 0
    else
      hit = rand(rng) < p
      patt[i] = hit
      miss_count = hit ? 0 : miss_count + 1
    end
  end
  return patt
end

function pattern_K_wrapper(Km, call_flag)
  return NoisyReach.K_uncertain_with_pattern_flag(Km, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
end

function compute_call_rate(max_miss)
  sys = benchmarks[:F1]
  _sys, Kmat = synthesize(sys, hd, Dc_e, Dc_c, 0.0)
  x0 = fill(1000.0, size(_sys.A, 1))
  stats = zeros(N)
  for t in 1:N
    rng = MersenneTwister(1000 + t)
    pattern = gen_cr_pattern(P_CALL, max_miss, H, rng)
    _, _, calls = NoisyReach.simulate_with_pattern(_sys, H, x0, pattern_K_wrapper, pattern, Kmat)
    stats[t] = sum(Int.(calls)) / H
  end
  return mean(stats), std(stats)
end

for (mm, label) in ((1, "mm1"), (3, "mm3"))
  mean_rate, std_rate = compute_call_rate(mm)
  println(@sprintf("cr_p0.6_%s: cloud call rate = %.2f%% (std=%.2f)", label, mean_rate*100, std_rate*100))
end
