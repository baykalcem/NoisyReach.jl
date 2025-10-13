# experiments/debug_pattern_call.jl
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
Pkg.instantiate()

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using NoisyReach
using Random

Random.seed!(42)
sys = benchmarks[:F1]
hd = 0.02
Dcₑ = 0.005
Dcₔ = 0.04
α = 0.5
_sys, K = synthesize(sys, hd, Dcₑ, Dcₔ, α)
H = 5
pattern = [(i - 1) % 3 == 0 for i in 1:H]
println("pattern=", pattern)
reset_cloud_state!(pattern)

K_wrapper = function(Kmat, rest...)
    call_flag = isempty(rest) ? true : rest[1]
    println("K_wrapper called with call_flag=", call_flag)
    Km = K_uncertain_with_pattern_flag(Kmat, 0.3, 0.2, 0.0, 0.0, call_flag)
    println("-> Generated edge row=", Km[1, :], " cloud row=", Km[2, :])
    println("NoisyReach.CLOUD_STATE.prev_cloud_input after gen = ", NoisyReach.CLOUD_STATE.prev_cloud_input)
    return Km
end

for k in 1:3
    call_flag = should_call_cloud()
    println("t=", k, " call_flag=", call_flag)
    Km = K_wrapper(K, call_flag)
    println("Returned cloud row=", Km[2, :])
    println("NoisyReach.CLOUD_STATE.prev_cloud_input now=", NoisyReach.CLOUD_STATE.prev_cloud_input)
    println("---")
end
