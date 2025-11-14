#!/usr/bin/env julia
using Random, Printf, Statistics

const N_TRIALS = 200
const H = 1000
const PROB = 0.6

function generate_pattern(p, H, rng, max_miss::Union{Int, Nothing})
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

function longest_miss(patt)
  current = 0
  longest = 0
  for hit in patt
    if hit
      longest = max(longest, current)
      current = 0
    else
      current += 1
    end
  end
  return max(longest, current)
end

const MODES = [
  ("Random 0.6", nothing),
  ("Random 0.6 MM1", 1),
  ("Random 0.6 MM3", 3),
]

for (name, max_miss) in MODES
  longest_per_trial = zeros(Int, N_TRIALS)
  total_misses = zeros(Int, N_TRIALS)
  for trial in 1:N_TRIALS
    rng = MersenneTwister(1_000_000 + trial)
    patt = generate_pattern(PROB, H, rng, max_miss)
    longest_per_trial[trial] = longest_miss(patt)
    total_misses[trial] = count(!, patt)
  end
  println(name)
  println("  max streak: ", maximum(longest_per_trial))
  println("  mean longest streak: ", mean(longest_per_trial))
  println("  std longest streak: ", std(longest_per_trial))
  println("  average misses per trial: ", mean(total_misses))
  println("  std misses per trial: ", std(total_misses))
end
