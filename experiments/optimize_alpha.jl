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
using Plots
using DelimitedFiles

const SIGMA_EDGE = 0.70
const SIGMA_CLOUD = 0.30
const H = 30
const N = 200

function run_optimize(system_sym::Symbol = :F1)
  alphagrid = collect(0.0:0.05:1.0)
  results = []
  detailed = []
  base_seed = 900000

  for α in alphagrid
    finals = Float64[]
    call_counts = Float64[]
    @printf("Evaluating alpha=%.3f\n", α)
    for t in 1:N
      seed = base_seed + t
      Random.seed!(seed)
      sys = benchmarks[system_sym]
      hd = 0.02; Dc_e = 0.005; Dc_c = 0.04
      _sys, Kmat = synthesize(sys, hd, Dc_e, Dc_c, α)
      x0 = fill(1000.0, size(_sys.A,1))

      # hybrid evaluation: edge noisy + cloud noisy each step
      K_h = K -> K_uncertain(K, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0)
      x, u = simulate(_sys, H, x0, K_h, Kmat)
      push!(finals, norm(x[end]))
      # hybrid always uses fresh cloud so calls = H
      push!(call_counts, H)
      push!(detailed, (system=string(system_sym), alpha=α, trial=t, final=norm(x[end]), calls=H))
    end
    mean_f = mean(finals)
    std_f = std(finals)
    mean_calls = mean(call_counts)
    std_calls = std(call_counts)
    push!(results, (system=string(system_sym), alpha=α, mean_final=mean_f, std_final=std_f, mean_calls=mean_calls, std_calls=std_calls))
  end

  # Write summary CSV
  summary_file = joinpath(@__DIR__, string("alpha_search_", string(system_sym), "_summary.csv"))
  open(summary_file, "w") do io
    println(io, "system,alpha,mean_final,std_final,mean_calls,std_calls")
    for r in results
      println(io, @sprintf("%s,%.3f,%.6f,%.6f,%.3f,%.3f", r.system, r.alpha, r.mean_final, r.std_final, r.mean_calls, r.std_calls))
    end
  end
  println("Wrote $summary_file")

  # Write detailed CSV
  detailed_file = joinpath(@__DIR__, string("alpha_search_", string(system_sym), "_detailed.csv"))
  open(detailed_file, "w") do io
    println(io, "system,alpha,trial,final,calls")
    for d in detailed
      println(io, @sprintf("%s,%.3f,%d,%.6f,%.3f", d.system, d.alpha, d.trial, d.final, d.calls))
    end
  end
  println("Wrote $detailed_file")

  # Plot mean_final ± std vs alpha
  alphas = [r.alpha for r in results]
  means = [r.mean_final for r in results]
  stds = [r.std_final for r in results]
  plt = plot(alphas, means, ribbon=stds, xlabel="alpha", ylabel="mean final ||x||", title=string("Alpha sweep for ", string(system_sym)), legend=false)
  out = joinpath(@__DIR__, string("alpha_vs_final_norm_", string(system_sym), ".png"))
  savefig(plt, out)
  println("Wrote $out")

  return results, detailed
end

if abspath(PROGRAM_FILE) == @__FILE__
  results, detailed = run_optimize(:F1)
end
