using Distributions: Normal

unzip(a) = (getfield.(a, x) for x in fieldnames(eltype(a)))

global COUNTER = 0
global CLOUD_INPUT_COUNTER = 0  # New counter for cloud input patterns

"""normal_sample(σ, μ)
Returns a sample from a Normal(μ, σ) distribution.
"""
function normal_sample(σ::Real, μ::Real)
  𝒩 = Normal(μ, σ)
  return rand(𝒩)
end

"""iid_sample(list)
Return a random element sampled i.i.d. from `list`.
"""
function iid_sample(list::AbstractVector)
  return rand(list)
end

"""seq_sample(list)
Return an element from `list` in sequence (cyclic) using a global counter.
"""
function seq_sample(list::AbstractVector)
  global COUNTER
  COUNTER += 1
  return list[(COUNTER - 1) % length(list) + 1]
end

"""Return the unchanged controller matrix K."""
function K_certain(K::AbstractMatrix)
  return K
end

"""K_uncertain(K, list)
Apply i.i.d. multiplicative deviations to the controller gains using samples from `list`.
"""
function K_uncertain(K::AbstractMatrix, list::AbstractVector)
  λ = [iid_sample(list) for _ in 1:size(K, 2)-1]
  K_ = [(K[1, 1:end-1] .* (1 .- λ)); K[1, end]]'
  return K_
end

"""K_uncertain(K, σ, μ)
Apply Gaussian deviations to controller gains (multiplicative noise with mean μ and std σ).
"""
function K_uncertain(K::AbstractMatrix, σ::Real, μ::Real)
  λ = [normal_sample(σ, μ) for _ in 1:size(K, 2)-1]
  K_ = [(K[1, 1:end-1] .* (1 .- λ)); K[1, end]]'
  return K_
end

# Store previous cloud input for hold functionality
mutable struct CloudInputState
  prev_cloud_input::Union{Vector{Float64}, Nothing}
  pattern::Vector{Bool}  # hit/miss pattern (true = hit, false = miss)
  pattern_index::Int
end

const CLOUD_STATE = CloudInputState(nothing, Bool[], 1)

"""reset_cloud_state!(pattern)
Reset the cloud input state with a new hit/miss pattern.
"""
function reset_cloud_state!(pattern::Vector{Bool})
  global CLOUD_STATE
  CLOUD_STATE.prev_cloud_input = nothing
  CLOUD_STATE.pattern = pattern
  CLOUD_STATE.pattern_index = 1
  return nothing
end

"""should_call_cloud()
Return true if the current pattern position indicates a cloud call; advances pattern index.
"""
function should_call_cloud()
  global CLOUD_STATE
  if isempty(CLOUD_STATE.pattern)
    return true
  end
  should_call = CLOUD_STATE.pattern[CLOUD_STATE.pattern_index]
  CLOUD_STATE.pattern_index = (CLOUD_STATE.pattern_index % length(CLOUD_STATE.pattern)) + 1
  return should_call
end

"""K_uncertain_with_pattern(K, σ1, σ2, μ1, μ2)
Compute uncertain controller gains for edge (first row) and cloud (second row).
When the pattern indicates a miss, the cloud gain is held at the previous value.
"""
function K_uncertain_with_pattern(K::AbstractMatrix, σ1::Real, σ2::Real, μ1::Real, μ2::Real)
  global CLOUD_STATE
  # Edge input (first controller row)
  λ1 = [normal_sample(σ1, μ1) for _ in 1:size(K, 2)-1]
  edge_input = [(K[1, 1:end-1] .* (1 .- λ1)); K[1, end]]'

  if should_call_cloud()
    # Compute fresh cloud input
    λ2 = [normal_sample(σ2, μ2) for _ in 1:size(K, 2)-1]
    cloud_input = [(K[2, 1:end-1] .* (1 .- λ2)); K[2, end]]'
    CLOUD_STATE.prev_cloud_input = cloud_input[:]
  else
    # Hold previous cloud input
    if CLOUD_STATE.prev_cloud_input === nothing
      λ2 = [normal_sample(σ2, μ2) for _ in 1:size(K, 2)-1]
      cloud_input = [(K[2, 1:end-1] .* (1 .- λ2)); K[2, end]]'
      CLOUD_STATE.prev_cloud_input = cloud_input[:]
    else
      cloud_input = reshape(CLOUD_STATE.prev_cloud_input, 1, :)
    end
  end

  K_ = [edge_input; cloud_input]
  return K_
end

"""K_uncertain_with_pattern_flag(K, σ1, σ2, μ1, μ2, call_flag)
Variant that takes an explicit boolean `call_flag` indicating whether the cloud is called.
If `call_flag` is false, the previous cloud input is held (if present).
"""
function K_uncertain_with_pattern_flag(K::AbstractMatrix, σ1::Real, σ2::Real, μ1::Real, μ2::Real, call_flag::Bool)
  # Edge input (first controller row)
  λ1 = [normal_sample(σ1, μ1) for _ in 1:size(K, 2)-1]
  edge_input = [(K[1, 1:end-1] .* (1 .- λ1)); K[1, end]]'

  if call_flag
    λ2 = [normal_sample(σ2, μ2) for _ in 1:size(K, 2)-1]
    cloud_input = [(K[2, 1:end-1] .* (1 .- λ2)); K[2, end]]'
    CLOUD_STATE.prev_cloud_input = cloud_input[:]
  else
    if CLOUD_STATE.prev_cloud_input === nothing
      # If no previous cloud input, fall back to generating one but still store it
      λ2 = [normal_sample(σ2, μ2) for _ in 1:size(K, 2)-1]
      cloud_input = [(K[2, 1:end-1] .* (1 .- λ2)); K[2, end]]'
      CLOUD_STATE.prev_cloud_input = cloud_input[:]
    else
      cloud_input = reshape(CLOUD_STATE.prev_cloud_input, 1, :)
    end
  end

  K_ = [edge_input; cloud_input]
  return K_
end

# Provide an overload with the original name that accepts an explicit call flag.
function K_uncertain_with_pattern(K::AbstractMatrix, σ1::Real, σ2::Real, μ1::Real, μ2::Real, call_flag::Bool)
  return K_uncertain_with_pattern_flag(K, σ1, σ2, μ1, μ2, call_flag)
end

"""should_call_cloud_controldiff(x, Kmat, θ; compare=:scalar, σ_edge=SIGMA_EDGE, μ_edge=0.0, rng=GLOBAL_RNG)

Decide whether to call the cloud based on the difference between the edge's
computed control and the nominal cloud control. Returns `true` when the
absolute difference (or norm) exceeds threshold `θ`.

- compare=:scalar compares the cloud-channel scalar (second channel) absolute diff
- compare=:norm compares vector 2-norm of difference
"""
function should_call_cloud_controldiff(x::AbstractVector, Kmat::AbstractMatrix, θ::Real; compare::Symbol=:scalar, σ_edge::Real=0.0, μ_edge::Real=0.0)
  # Nominal cloud control (deterministic)
  K_nom = K_certain(Kmat)

  # Edge-side control: sample edge multipliers for both rows using K_uncertain
  # so we get the edge's view of both control channels (first=row for edge, second=row for cloud)
  K_edge_sampled = K_uncertain(Kmat, σ_edge, σ_edge, μ_edge, μ_edge)
  u_edge = -K_edge_sampled * x

  # Nominal cloud control vector
  u_cloud_nom = -K_nom * x

  if compare == :scalar
    # compare second channel (cloud channel)
    # handle length > 1 vectors
    idx = min(2, length(u_edge))
    val = abs(u_edge[idx] - u_cloud_nom[idx])
    return val > θ
  elseif compare == :norm
    return norm(u_edge - u_cloud_nom) > θ
  else
    error("Unknown compare mode: $compare")
  end
end

"""K_uncertain(K, σ1, σ2, μ1, μ2)
Original two-row uncertain K generator.
"""
function K_uncertain(K::AbstractMatrix, σ1::Real, σ2::Real, μ1::Real, μ2::Real)
  λ1 = [normal_sample(σ1, μ1) for _ in 1:size(K, 2)-1]
  λ2 = [normal_sample(σ2, μ2) for _ in 1:size(K, 2)-1]
  K_ = [
    [(K[1, 1:end-1] .* (1 .- λ1)); K[1, end]]';
    [(K[2, 1:end-1] .* (1 .- λ2)); K[2, end]]'
  ]
  return K_
end

function has_converged(x_ref::Vector{<:Real}, x::Vector{<:Real}; threshold::Real=0.01)
  return all(abs.(x .- x_ref) .<= threshold)
end

function first_convergence(x_ref::AbstractVector, xs::AbstractVector; threshold::Real=0.01)
  return findfirst(x -> has_converged(x_ref, x, threshold=threshold), xs)
end

"""create_pattern(pattern_type::Symbol, period::Int, total_length::Int=1000)
Create common hit/miss patterns for testing. Supported types: :every_n, :alternating, :burst.
"""
function create_pattern(pattern_type::Symbol, period::Int, total_length::Int=1000)
  pattern = Bool[]
  if pattern_type == :every_n
    for i in 1:total_length
      push!(pattern, (i - 1) % period == 0)
    end
  elseif pattern_type == :alternating
    for i in 1:total_length
      push!(pattern, (i - 1) % (2 * period) < period)
    end
  elseif pattern_type == :burst
    for i in 1:total_length
      cycle_pos = (i - 1) % (2 * period)
      push!(pattern, cycle_pos < period)
    end
  else
    error("Unknown pattern type: $pattern_type")
  end
  return pattern
end