#!/usr/bin/env julia
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
try Pkg.instantiate() catch end

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using NoisyReach, Random, Statistics, LinearAlgebra, Printf
try
  import Plots
catch
  Pkg.add("Plots")
  import Plots
end
try
  import StatsPlots
catch
  Pkg.add("StatsPlots")
  import StatsPlots
end

const SIGMA_EDGE = 0.70
const SIGMA_CLOUD = 0.30
const H = 30
const N = 200

function make_every_n(n)
  return [(i-1) % n == 0 for i in 1:H]
end
function make_alternating(p)
  return [(i-1) % (2*p) < p for i in 1:H]
end
function make_burst(on, cycle)
  p = Bool[]; for i in 1:H push!(p, ((i-1) % cycle) < on) end; return p
end
function make_constrained_random(p_hit::Float64, max_miss::Int, seed::Int)
  Random.seed!(seed)
  pat = Bool[]; cur_miss=0
  for i in 1:H
    if cur_miss >= max_miss
      push!(pat, true); cur_miss=0
    else
      hit = rand() < p_hit
      push!(pat, hit)
      cur_miss = hit ? 0 : cur_miss+1
    end
  end
  return pat
end

function run_pair_for_pattern(patt, seed)
  Random.seed!(seed)
  sys = benchmarks[:F1]
  hd = 0.02; Dcₑ = 0.005; Dcₔ = 0.04; α = 0.5
  _sys, K = synthesize(sys, hd, Dcₑ, Dcₔ, α)
  x0 = fill(1000.0, size(_sys.A,1))

  # pattern (hybrid with holds)
  reset_cloud_state!(patt)
  K_wrapper = function(Kmat, rest...)
    call_flag = isempty(rest) ? true : rest[1]
    return K_uncertain_with_pattern_flag(Kmat, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
  end
  x_p, u_p, calls = simulate_with_pattern(_sys, H, x0, K_wrapper, patt, K)
  final_p = norm(x_p[end])

  # all_edge baseline
  K_gen_edge = Kmat -> K_uncertain(Kmat, SIGMA_EDGE, SIGMA_EDGE, 0.0, 0.0)
  x_e, u_e = simulate(_sys, H, x0, K_gen_edge, K)
  final_e = norm(x_e[end])

  return final_p, final_e
end

top_patterns = [
  ("burst_2of4", make_burst(2,4)),
  ("alternating_2", make_alternating(2)),
  ("cr_p0.60_mm1", (0.60,1)),
  ("every_1", make_every_n(1)),
  ("cr_p0.60_mm3", (0.60,3))
]

using Plots
plots = Dict()

for (name, pattval) in top_patterns
  finals_p = Float64[]; finals_e = Float64[]
  for t in 1:N
    seed = 20251012 + t
    if isa(pattval, Tuple)
      p_hit, mm = pattval
      patt = make_constrained_random(p_hit, mm, seed)
    else
      patt = pattval
    end
    fp, fe = run_pair_for_pattern(patt, seed)
    push!(finals_p, fp); push!(finals_e, fe)
  end

  # bar means
  m_p = mean(finals_p); s_p = std(finals_p)
  m_e = mean(finals_e); s_e = std(finals_e)
  println(@sprintf("%s: mean_p=%.6g ± %.6g, mean_e=%.6g ± %.6g", name, m_p, s_p, m_e, s_e))

  # paired differences
  diffs = finals_p .- finals_e

  # create plot: bar with errorbars + paired boxplot
  p1 = bar([1,2], [m_p, m_e], yerr=[s_p, s_e], labels=["pattern","all_edge"], title=name, xticks=([1,2], ["pattern","all_edge"]))
  p2 = StatsPlots.boxplot([fill("pattern",N); fill("all_edge",N)], vcat(finals_p, finals_e), label="", rotation=45, ylabel="final norm")
  combined = plot(p1, p2, layout=(1,2), size=(1000,400))
  outpng = joinpath(@__DIR__, "pattern_$(name).png")
  savefig(combined, outpng)
  println("Wrote plot: $outpng")
  plots[name] = outpng
end

println("Done plotting top patterns.")
