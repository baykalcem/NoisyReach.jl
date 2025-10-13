#!/usr/bin/env julia
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
Pkg.instantiate()

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using NoisyReach, Random, Statistics, LinearAlgebra, Printf

const SIGMA_EDGE = 0.70
const SIGMA_CLOUD = 0.30
const H = 30
const N = 200

function make_every_n(n)
  return [(i-1) % n == 0 for i in 1:H]
end

function make_alternating(period)
  return [(i-1) % (2*period) < period for i in 1:H]
end

function make_burst(on, cycle)
  p = Bool[]
  for i in 1:H
    push!(p, ((i-1) % cycle) < on)
  end
  return p
end

function make_constrained_random(p_hit::Float64, max_miss::Int, seed::Int)
  Random.seed!(seed)
  pat = Bool[]
  cur_miss = 0
  for i in 1:H
    if cur_miss >= max_miss
      # force a hit
      push!(pat, true)
      cur_miss = 0
    else
      hit = rand() < p_hit
      push!(pat, hit)
      if hit
        cur_miss = 0
      else
        cur_miss += 1
      end
    end
  end
  return pat
end

function run_one_pair(pattern::Vector{Bool}, seed::Int)
  Random.seed!(seed)
  sys = benchmarks[:F1]
  hd = 0.02
  Dcₑ = 0.005
  Dcₔ = 0.04
  α = 0.5
  _sys, K = synthesize(sys, hd, Dcₑ, Dcₔ, α)
  x0 = fill(1000.0, size(_sys.A,1))

  # pattern (hybrid but cloud only on pattern hits)
  reset_cloud_state!(pattern)
  K_wrapper = function(Kmat, rest...)
    call_flag = isempty(rest) ? true : rest[1]
    return K_uncertain_with_pattern_flag(Kmat, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
  end
  x_p, u_p, calls = simulate_with_pattern(_sys, H, x0, K_wrapper, pattern, K)
  final_p = norm(x_p[end])

  # all_edge baseline: edge computes both channels
  K_gen_edge = Kmat -> K_uncertain(Kmat, SIGMA_EDGE, SIGMA_EDGE, 0.0, 0.0)
  x_e, u_e = simulate(_sys, H, x0, K_gen_edge, K)
  final_e = norm(x_e[end])

  return final_p, final_e
end

patterns = Dict{String,Any}()

# deterministic families
for n in 1:8
  patterns["every_$n"] = make_every_n(n)
end
for p in 1:4
  patterns["alternating_$p"] = make_alternating(p)
end
patterns["burst_1of4"] = make_burst(1,4)
patterns["burst_2of4"] = make_burst(2,4)
patterns["burst_3of4"] = make_burst(3,4)

# constrained random families (vary p_hit and max_miss)
for p_hit in (0.3, 0.4, 0.5, 0.6)
  for max_miss in (1,2,3,4,6)
    name = @sprintf("cr_p%.2f_mm%d", p_hit, max_miss)
    patterns[name] = (p_hit, max_miss)
  end
end

results = Dict{String, Dict{Symbol,Any}}()

for (pname, pattval) in patterns
  finals_p = Float64[]
  finals_e = Float64[]
  for t in 1:N
    seed = 20251012 + t
    if isa(pattval, Tuple)
      p_hit, mm = pattval
      patt = make_constrained_random(p_hit, mm, seed)
    else
      patt = pattval
    end
    fp, fe = run_one_pair(patt, seed)
    push!(finals_p, fp)
    push!(finals_e, fe)
  end
  paired = finals_p .- finals_e
  results[pname] = Dict(:mean_delta => mean(paired), :std_delta => std(paired), :mean_pattern => mean(finals_p), :mean_all_edge => mean(finals_e))
  println(@sprintf("%s: mean_delta=%.6g std=%.6g mean_p=%.6g mean_e=%.6g", pname, results[pname][:mean_delta], results[pname][:std_delta], results[pname][:mean_pattern], results[pname][:mean_all_edge]))
end

# report best (most negative delta)
sorted = sort(collect(results), by = x -> x[2][:mean_delta])
println("\nTop candidates (pattern better => negative mean_delta):")
for (name, info) in sorted[1:10]
  println(@sprintf("%s: mean_delta=%.6g mean_p=%.6g mean_e=%.6g", name, info[:mean_delta], info[:mean_pattern], info[:mean_all_edge]))
end

CSVpath = joinpath(@__DIR__, "pattern_search_results.csv")
open(CSVpath, "w") do io
  println(io, "pattern,mean_delta,std_delta,mean_pattern,mean_all_edge")
  for (name, info) in results
    println(io, "$(name),$(info[:mean_delta]),$(info[:std_delta]),$(info[:mean_pattern]),$(info[:mean_all_edge])")
  end
end

println("Wrote summary to $CSVpath")
