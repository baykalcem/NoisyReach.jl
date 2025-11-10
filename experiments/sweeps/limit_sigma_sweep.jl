#!/usr/bin/env julia
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
Pkg.instantiate()

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using NoisyReach, Random, Statistics, LinearAlgebra, Printf

const H = 100
const N = 200
const x0_value = 10.0

function run_one(sigma::Float64, seed::Int; pattern=nothing)
  Random.seed!(seed)
  sys = benchmarks[:F1]
  hd = 0.02
  Dcₑ = 0.005
  Dcₔ = 0.04
  α = 0.5
  _sys, K = synthesize(sys, hd, Dcₑ, Dcₔ, α)
  x0 = fill(x0_value, size(_sys.A, 1))

  results = Dict{Symbol,Float64}()

  # oracle (reference)
  K_gen = Kmat -> K_certain(Kmat)
  x_o, u_o = simulate(_sys, H, x0, K_gen, K)
  results[:oracle] = norm(x_o[end])

  # all_cloud: both rows use cloud sigma (here same as sigma)
  K_gen = Kmat -> K_uncertain(Kmat, sigma, sigma, 0.0, 0.0)
  x_ac, u_ac = simulate(_sys, H, x0, K_gen, K)
  results[:all_cloud] = norm(x_ac[end])

  # always: edge computes both rows (use edge sigma for both)
  K_gen = Kmat -> K_uncertain(Kmat, sigma, sigma, 0.0, 0.0)
  x_al, u_al = simulate(_sys, H, x0, K_gen, K)
  results[:always] = norm(x_al[end])

  # pattern: random50 for this trial
  Random.seed!(seed)
  patt = [rand() < 0.5 for _ in 1:H]
  reset_cloud_state!(patt)
  K_wrapper = function(Kmat, rest...)
    call_flag = isempty(rest) ? true : rest[1]
    return K_uncertain_with_pattern_flag(Kmat, sigma, sigma, 0.0, 0.0, call_flag)
  end
  x_p, u_p, calls = simulate_with_pattern(_sys, H, x0, K_wrapper, patt, K)
  results[:pattern] = norm(x_p[end])

  return results
end

sigmas = [0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 1e-4]

outpath = joinpath(@__DIR__, "limit_sigma_sweep.csv")
open(outpath, "w") do io
  println(io, "sigma,mode,mean_final,std_final")
  for s in sigmas
    finals = Dict(m => Float64[] for m in [:oracle, :all_cloud, :always, :pattern])
    for t in 1:N
      seed = 20251012 + t
      r = run_one(s, seed)
      for m in keys(r)
        push!(finals[m], r[m])
      end
    end
    for m in keys(finals)
      println(io, @sprintf("%.6g,%s,%.12g,%.12g", s, string(m), mean(finals[m]), std(finals[m])))
    end
    println("Done sigma=$(s): oracle=$(mean(finals[:oracle])) pattern=$(mean(finals[:pattern])) all_cloud=$(mean(finals[:all_cloud])) always=$(mean(finals[:always]))")
  end
end

println("Wrote results to $outpath")
