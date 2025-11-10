#!/usr/bin/env julia
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
Pkg.instantiate()

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using NoisyReach, Random, LinearAlgebra, Printf

const SIGMA_EDGE = 0.70
const SIGMA_CLOUD = 0.30
const H = 30

function gen_cr_pattern(p::Float64, max_miss::Int, H::Int, rng::AbstractRNG)
  patt = Bool[]
  miss_count = 0
  for i in 1:H
    if miss_count >= max_miss
      push!(patt, true)
      miss_count = 0
    else
      hit = rand(rng) < p
      push!(patt, hit)
      miss_count = hit ? 0 : miss_count + 1
    end
  end
  return patt
end

function run_trace(seed::Int)
  rng = MersenneTwister(seed)
  # system setup
  sys = benchmarks[:F1]
  hd = 0.02; Dc_e = 0.005; Dc_c = 0.04; α = 0.5
  _sys, Kmat = synthesize(sys, hd, Dc_e, Dc_c, α)
  x0 = fill(1000.0, size(_sys.A,1))

  # pattern
  patt = gen_cr_pattern(0.60, 1, H, rng)
  println("Pattern (first 30): ", patt)
  reset_cloud_state!(patt)

  x = Vector{Vector{Float64}}(undef, H+1)
  u = Vector{Vector{Float64}}(undef, H)
  x[1] = x0

  println("Seed = ", seed)
  println("--- Tracing first 10 timesteps ---")
  for k in 1:10
    call_flag = should_call_cloud()
    println("\nStep ", k, ": call_flag = ", call_flag)

    # sample edge multipliers and build edge input
    bb1 = [normal_sample(SIGMA_EDGE, 0.0) for _ in 1:size(Kmat,2)-1]
    edge_input = [(Kmat[1, 1:end-1] .* (1 .- bb1)); Kmat[1, end]]'
    @printf("  edge multipliers = %s\n", repr(bb1))
    @printf("  edge_input = %s\n", repr(edge_input))

    # cloud sampling or hold
    if call_flag
      bb2 = [normal_sample(SIGMA_CLOUD, 0.0) for _ in 1:size(Kmat,2)-1]
      cloud_input = [(Kmat[2, 1:end-1] .* (1 .- bb2)); Kmat[2, end]]'
      NoisyReach.CLOUD_STATE.prev_cloud_input = cloud_input[:]
      @printf("  cloud multipliers (fresh) = %s\n", repr(bb2))
      @printf("  cloud_input (fresh) = %s\n", repr(cloud_input))
    else
      if NoisyReach.CLOUD_STATE.prev_cloud_input === nothing
        bb2 = [normal_sample(SIGMA_CLOUD, 0.0) for _ in 1:size(Kmat,2)-1]
        cloud_input = [(Kmat[2, 1:end-1] .* (1 .- bb2)); Kmat[2, end]]'
        NoisyReach.CLOUD_STATE.prev_cloud_input = cloud_input[:]
        @printf("  cloud multipliers (fallback) = %s\n", repr(bb2))
        @printf("  cloud_input (fallback) = %s\n", repr(cloud_input))
      else
        cloud_input = reshape(NoisyReach.CLOUD_STATE.prev_cloud_input, 1, :)
        @printf("  cloud_input (held) = %s\n", repr(cloud_input))
      end
    end

    K_ = [edge_input; cloud_input]
    u_k = -K_ * x[k]
    # enforce simulator-level hold behavior
    if !call_flag && k > 1 && length(u_k) >= 2
      u_k2 = copy(u_k)
      u_k2[2] = u[k-1][2]
      applied_u = u_k2
    else
      applied_u = u_k
    end
    u[k] = applied_u

    x[k+1] = _sys.A * x[k] + _sys.B * u[k]

    @printf("  applied u = %s\n", repr(u[k]))
    @printf("  next x = %s\n", repr(x[k+1]))
  end
  println("--- trace complete ---")
end

run_trace(20251113)
