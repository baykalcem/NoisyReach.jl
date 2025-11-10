# experiments/diag_order.jl
# Diagnostic: print controller gains and final norms for a single seed
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
Pkg.instantiate()

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using NoisyReach, Random, LinearAlgebra

seed = 42
Random.seed!(seed)

sys = benchmarks[:F1]
hd = 0.02
Dcₑ = 0.005
Dcₔ = 0.04
α = 0.5
_sys, K = synthesize(sys, hd, Dcₑ, Dcₔ, α)
H = 30
x0 = fill(1000.0, size(_sys.A, 1))
pattern = [(i - 1) % 2 == 0 for i in 1:H]

SIGMA_EDGE = 0.30
SIGMA_CLOUD = 0.0

println("seed=$seed, SIGMA_EDGE=$SIGMA_EDGE, SIGMA_CLOUD=$SIGMA_CLOUD")

# Oracle
K_oracle = K_certain(K)
x_o, u_o = simulate(_sys, H, x0, Kmat -> K_oracle, K)
println("oracle final norm = ", norm(x_o[end]))
println("oracle K (first two rows):")
println(K_oracle[1:2, :])

# all_cloud
K_gen_all = Kmat -> K_uncertain(Kmat, SIGMA_CLOUD, SIGMA_CLOUD, 0.0, 0.0)
# show a sample K used at first step
K_sample_all = K_gen_all(K)
println("all_cloud sample K rows:")
println(K_sample_all[1:2, :])
x_a, u_a = simulate(_sys, H, x0, K_gen_all, K)
println("all_cloud final norm = ", norm(x_a[end]))

# always
K_gen_always = Kmat -> K_uncertain(Kmat, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0)
K_sample_always = K_gen_always(K)
println("always sample K rows:")
println(K_sample_always[1:2, :])
x_al, u_al = simulate(_sys, H, x0, K_gen_always, K)
println("always final norm = ", norm(x_al[end]))

# pattern: print first few calls and K returned by wrapper
reset_cloud_state!(pattern)
K_wrapper = function(Kmat, rest...)
  call_flag = isempty(rest) ? true : rest[1]
  Km = K_uncertain_with_pattern_flag(Kmat, SIGMA_EDGE, SIGMA_CLOUD, 0.0, 0.0, call_flag)
  println("K_wrapper call_flag=", call_flag, " -> cloud row=", Km[2, :])
  return Km
end
x_p, u_p, cloud_calls = simulate_with_pattern(_sys, H, x0, K_wrapper, pattern, K)
println("pattern final norm = ", norm(x_p[end]))
println("pattern cloud_calls (first 10): ", cloud_calls[1:10])

println("Final norms: oracle=$(norm(x_o[end])), all_cloud=$(norm(x_a[end])), always=$(norm(x_al[end])), pattern=$(norm(x_p[end]))")
