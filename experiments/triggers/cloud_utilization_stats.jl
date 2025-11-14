#!/usr/bin/env julia
using Random, Statistics, Printf

const H = 1000
const P_CALL = 0.6
const TRIALS = 1000

function gen_pattern(p::Float64, H::Int, rng::AbstractRNG, max_miss::Union{Int, Nothing})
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

function run_mode(name::String, max_miss::Union{Int, Nothing})
  utilizations = zeros(TRIALS)
  for trial in 1:TRIALS
    rng = MersenneTwister(1_500_000 + trial)
    patt = gen_pattern(P_CALL, H, rng, max_miss)
    utilizations[trial] = sum(patt) / H * 100
  end
  println(name)
  println(@sprintf("  mean utilization = %.2f%%", mean(utilizations)))
  println(@sprintf("  std utilization  = %.2f%%", std(utilizations)))
end

modes = [
  ("Random 0.6", nothing),
  ("Random 0.6 MM1", 1),
  ("Random 0.6 MM2", 2),
]

for (name, max_miss) in modes
  run_mode(name, max_miss)
end
