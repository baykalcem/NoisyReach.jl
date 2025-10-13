#!/usr/bin/env julia
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
try
  Pkg.instantiate()
catch
  # ignore
end

# Ensure Plots is available
try
  import Plots
catch
  Pkg.add("Plots")
  import Plots
end

using CSV, DataFrames, Plots, Printf

infile = joinpath(@__DIR__, "limit_sigma_sweep.csv")
df = CSV.read(infile, DataFrame)

# df columns: sigma,mode,mean_final,std_final
# Map 'always' to 'all_edge' for clearer labeling
df.mode = replace.(string.(df.mode), "always" => "all_edge")
grouped = groupby(df, :mode)
sigmas = unique(df.sigma)
sigmas_sorted = sort(sigmas)

palette = Dict("oracle"=>:black, "pattern"=>:red, "all_cloud"=>:blue, "all_edge"=>:green)
plt = plot(xaxis=:log10, xlabel="sigma (log scale)", ylabel="mean final-state norm", title="Convergence to oracle as sigma→0")

for g in grouped
  mode = string(g.mode[1])
  means = [mean(g.mean_final[g.sigma .== s]) for s in sigmas_sorted]
  stds = [mean(g.std_final[g.sigma .== s]) for s in sigmas_sorted]
  plot!(sigmas_sorted, means, yerror=stds, label=mode, color=palette[mode], marker=:o)
end

outpng = joinpath(@__DIR__, "limit_sigma_sweep.png")
outsvg = joinpath(@__DIR__, "limit_sigma_sweep.svg")
savefig(plt, outpng)
savefig(plt, outsvg)
println("Wrote plots: $outpng and $outsvg")
