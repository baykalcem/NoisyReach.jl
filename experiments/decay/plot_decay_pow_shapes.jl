#!/usr/bin/env julia
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
try Pkg.instantiate() catch end

try
  import Plots
catch
  Pkg.add("Plots")
  import Plots
end
using Plots, Printf

p_start = 0.8
p_end = 0.2
H = 30
taus = range(0.0, 1.0, length=H)
pow_vals = Dict("pow0_5" => 0.5, "pow1_0" => 1.0, "pow2_0" => 2.0)

plt = plot(title = "Decay p_t curves (p_start=0.8 → p_end=0.2)", xlabel="normalized time τ", ylabel="p_t", legend=:topright)
for (lbl, pow) in pow_vals
  p_t = [p_end + (p_start - p_end) * (1.0 - τ^pow) for τ in taus]
  plot!(taus, p_t, label = string("pow=", pow))
end
plot!(taus, [p_end + (p_start - p_end) * (1.0 - τ) for τ in taus], linestyle=:dash, label="linear (pow=1)")

out = joinpath(@__DIR__, "decay_p_t_curves.png")
savefig(plt, out)
println("Wrote $out")
