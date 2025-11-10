#!/usr/bin/env julia
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
Pkg.instantiate()

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using NoisyReach, Random, Statistics, LinearAlgebra

const SIGMA_EDGE = 0.30
const SIGMA_CLOUD = 0.01
const H = 100
const N = 200
const x0_value = 10.0

function run_trial_diagnose(seed::Int)
  Random.seed!(seed)
  sys = benchmarks[:F1]
  hd = 0.02
  Dcₑ = 0.005
  Dcₔ = 0.04
  α = 0.5
  _sys, K = synthesize(sys, hd, Dcₑ, Dcₔ, α)
  x0 = fill(x0_value, size(_sys.A, 1))

  # random50 pattern
  Random.seed!(seed)
  pattern = [rand() < 0.5 for _ in 1:H]
  reset_cloud_state!(pattern)

  K_wrapper = function(Kmat, rest...)
    call_flag = isempty(rest) ? true : rest[1]
    return K_uncertain_with_pattern_flag(Kmat, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
  end
  x, u, cloud_calls = simulate_with_pattern(_sys, H, x0, K_wrapper, pattern, K)

  final_norm = norm(x[end])
  total_calls = count(identity, cloud_calls)
  # compute max consecutive misses
  max_consec_misses = begin
    m = 0; cur = 0
    for c in cloud_calls
      if !c
        cur += 1
        m = max(m, cur)
      else
        cur = 0
      end
    end
    m
  end

  return (;seed, final_norm, total_calls, max_consec_misses)
end

rows = Vector{Tuple{Int,Float64,Int,Int}}()
for t in 1:N
  seed = 20250922 + t
  r = run_trial_diagnose(seed)
  push!(rows, (r.seed, r.final_norm, r.total_calls, r.max_consec_misses))
end

outpath = joinpath(@__DIR__, "random50_diagnostics.csv")
open(outpath, "w") do io
  println(io, "seed,final_norm,total_calls,max_consec_misses")
  for (s,fn,tc,mcm) in rows
    println(io, "$(s),$(fn),$(tc),$(mcm)")
  end
end

println("Saved diagnostics to experiments/random50_diagnostics.csv")

finals = [r[2] for r in rows]
totals = [r[3] for r in rows]
maxmiss = [r[4] for r in rows]

println("final_norm: mean=$(mean(finals)) ± $(std(finals))")
println("total_calls: mean=$(mean(totals)) ± $(std(totals))")
println("max_consec_misses: mean=$(mean(maxmiss)) ± $(std(maxmiss))")

println("Pearson corr(final_norm, total_calls) = ", cor(finals, float.(totals)))
println("Pearson corr(final_norm, max_consec_misses) = ", cor(finals, float.(maxmiss)))
