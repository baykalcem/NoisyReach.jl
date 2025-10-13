### A Pluto.jl notebook ###
# v0.20.17

#> [frontmatter]
#> title = "Edge Cloud Controllers"
#> description = "Designing controllers for split edge-cloud networks"
#> 
#>     [[frontmatter.author]]
#>     name = "Prateek Ganguli"
#>     url = "https://pganguli.github.io"

using Markdown
using InteractiveUtils

# This Pluto notebook uses @bind for interactivity. When running this notebook outside of Pluto, the following 'mock version' of @bind gives bound variables a default value (instead of an error).
macro bind(def, element)
    #! format: off
    return quote
        local iv = try Base.loaded_modules[Base.PkgId(Base.UUID("6e696c72-6542-2067-7265-42206c756150"), "AbstractPlutoDingetjes")].Bonds.initial_value catch; b -> missing; end
        local el = $(esc(element))
        global $(esc(def)) = Core.applicable(Base.get, el) ? Base.get(el) : iv(el)
        el
    end
    #! format: on
end

# ╔═╡ 6d3ba880-d5f7-4cdf-83db-fd321031f867
# ╠═╡ show_logs = false
begin
  import Pkg
  Pkg.activate("..")
  Pkg.instantiate()
  Pkg.add("ControlSystems")

  push!(LOAD_PATH, "$(@__DIR__)/../src")

  using NoisyReach
  using Random
  using Plots
  using Statistics
  using ControlSystems

  Random.seed!(123) # Setting the seed

  using PlutoUI
end

# ╔═╡ 78de028c-1eb1-4120-a3c5-455754ffa9fb
md"""
# Import Packages
"""

# ╔═╡ 08bed08d-7ce8-4f07-b055-c1e5b9e33ade
html"""
<style>
  img {
    max-width: 100% !important;
    max-height: 100% !important;
  }
</style>
"""

# ╔═╡ cb10d46e-378a-4726-90ea-e1f4b4be796f
md"""
# Configure Experiment
"""

# ╔═╡ 806e92e1-4ec6-41fd-b36e-6e018366a3ad


# ╔═╡ 3cd33b19-87de-4280-8a5f-73f071c08c4b
md"""
## Common Parameters
"""

# ╔═╡ ca5f1534-4201-4dab-a917-9d0d15b0f13d
begin
  sys = benchmarks[:F1]
  const N = 500
  const x0 = 1000.0
  const u0 = 0.0
  const hc = 1e-4
  nothing
end

# ╔═╡ f73455e6-e275-4b02-93fe-cb311a60fdc4
md"""
## Tunable Parameters
"""

# ╔═╡ 565778df-82b2-448d-a6bd-626d8fe7fc31
T = 2.5 #@bind T Slider(0.1:0.1:10, default=5, show_value=true)

# ╔═╡ 3635e9ac-8429-49bf-93dd-96eec97b807f
hd = 0.020 #@bind hd Slider(0:0.01:5, default=0.04, show_value=true)

# ╔═╡ 9e2f99ea-b711-492f-915d-4981325856e7
α = @bind α Slider(0:0.1:1, default=0.5, show_value=true)

# ╔═╡ ac159d66-9878-4aca-aa88-0dd576481010
Dcₑ = 0.005 #@bind Dcₑ Slider(0:0.001:5, default=0.019, show_value=true)

# ╔═╡ 24abfc73-8ff4-4a2b-b377-78c134fea835
Dcₔ = 0.040 #@bind Dcₔ Slider(0:0.001:5, default=0.098, show_value=true)

# ╔═╡ 8f06880f-0046-4569-a790-19b03988f36a
σₑ = 0.3 #@bind σₑ Slider(0:0.05:15, default=0.5, show_value=true)

# ╔═╡ f421fe0b-b121-4c74-9ea2-b45c328759b6
σₔ = 0.2 #@bind σₔ Slider(0:0.05:15, default=0.31, show_value=true)

# ╔═╡ 20d653a3-9489-4671-9432-ddad7e83bc8a
μₑ = 0.0 #@bind μₑ Slider(-5:0.05:5, default=0.0, show_value=true)

# ╔═╡ b6f3ab08-0c81-40aa-af99-e5f1c20cc318
μₔ = 0.0 #@bind μₔ Slider(-5:0.05:5, default=0.0, show_value=true)

# ╔═╡ f4ade97a-8c5c-11f0-3702-f71726f5ddcf
md"""
## Pattern Parameters (Optional)
"""

# ╔═╡ f4ade9c0-8c5c-11f0-0c3e-cfaa5ce49618
use_pattern = @bind use_pattern CheckBox(default=false)

# ╔═╡ f4ade9f2-8c5c-11f0-2e93-a7cec68bc153
pattern_type = @bind pattern_type Select([:every_3, :every_5, :alternating, :burst, :always], default=:every_3)

# ╔═╡ 0d3bfeca-b728-466a-a8c9-4b4187072d55
md"""
## Computed Parameters
"""

# ╔═╡ 2d2f7f38-fe61-44d4-b3a4-0bd584da7c1a
begin
  @show const n = floor(Int, Dcₔ / hd)
  @show const Hc = floor(Int, T / hc)
  @show const Hd = floor(Int, T / hd)
  nothing
end

# ╔═╡ f4adea9c-8c5c-11f0-11f9-b7714329f8d8
md"""
# Pattern Helper Functions
"""

# ╔═╡ f4adead8-8c5c-11f0-350b-a55cce040ff2
begin
  # Cloud input state management
  mutable struct CloudInputState
    prev_cloud_input::Union{Vector{Float64}, Nothing}
    pattern::Vector{Bool}
    pattern_index::Int
  end

  const CLOUD_STATE = CloudInputState(nothing, Bool[], 1)

  function reset_cloud_state!(pattern::Vector{Bool})
    global CLOUD_STATE
    CLOUD_STATE.prev_cloud_input = nothing
    CLOUD_STATE.pattern = pattern
    CLOUD_STATE.pattern_index = 1
  end

  function should_call_cloud()
    global CLOUD_STATE
    if isempty(CLOUD_STATE.pattern)
      return true
    end
    
    should_call = CLOUD_STATE.pattern[CLOUD_STATE.pattern_index]
    CLOUD_STATE.pattern_index = (CLOUD_STATE.pattern_index % length(CLOUD_STATE.pattern)) + 1
    return should_call
  end

  function K_uncertain_with_pattern(K::AbstractMatrix, σ₁::Real, σ₂::Real, μ₁::Real, μ₂::Real)
    global CLOUD_STATE
    
    # Always compute edge input
    λ₁ = [normal_sample(σ₁, μ₁) for _ in 1:size(K, 2)-1]
    edge_input = [(K[1, 1:end-1] .* (1 .- λ₁)); K[1, end]]'
    
    # Check pattern for cloud input
    if should_call_cloud()
      # Hit: compute new cloud input
      λ₂ = [normal_sample(σ₂, μ₂) for _ in 1:size(K, 2)-1]
      cloud_input = [(K[2, 1:end-1] .* (1 .- λ₂)); K[2, end]]'
      CLOUD_STATE.prev_cloud_input = cloud_input[:]
    else
      # Miss: hold previous cloud input
      if CLOUD_STATE.prev_cloud_input === nothing
        λ₂ = [normal_sample(σ₂, μ₂) for _ in 1:size(K, 2)-1]
        cloud_input = [(K[2, 1:end-1] .* (1 .- λ₂)); K[2, end]]'
        CLOUD_STATE.prev_cloud_input = cloud_input[:]
      else
        cloud_input = reshape(CLOUD_STATE.prev_cloud_input, 1, :)
      end
    end
    
    return [edge_input; cloud_input]
  end

  function simulate_with_pattern(sys::StateSpace, H::Integer, x₀::AbstractVector, K, pattern::Vector{Bool}, args...)
    reset_cloud_state!(pattern)
    
    x = Vector{Vector{Float64}}(undef, H + 1)
    u = Vector{Vector{Float64}}(undef, H)
    cloud_calls = Vector{Bool}(undef, H)

    x[1] = x₀
    for k in 1:H
      pattern_idx = ((k - 1) % length(pattern)) + 1
      cloud_calls[k] = pattern[pattern_idx]
      
      uₖ = let
        tmp = K(args...) * x[k]
        isa(tmp, AbstractVector) ? tmp : [tmp]
      end
      if any(ismissing.(uₖ))
        u[k] = k == 1 ? zeros(size(uₖ)) : u[k-1]
      else
        u[k] = uₖ
      end
      x[k+1] = sys.A * x[k] + sys.B * u[k]
    end

    return x, u, cloud_calls
  end

  function create_pattern(pattern_type::Symbol, period::Int, total_length::Int)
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
    end
    
    return pattern
  end
  
  nothing
end

# ╔═╡ e9b3e724-0703-4aec-a8be-1af5da0a9ebe
md"""
# Calculate Trajectory
"""

# ╔═╡ cb49ecee-ff53-4fa2-98be-e752885de5e2
md"""
## Ideal Trajectory
"""

# ╔═╡ 51add47f-1c67-4ac3-a3a2-d5d1f870c1a7
begin
  sys_c, K_c = synthesize(sys, hc)

  x₀ = fill(x0, size(sys.A, 1))
  xc, uc = simulate(sys_c, Hc, x₀, K_certain, K_c)
  nothing
end

# ╔═╡ 672d6769-0077-4c3a-9991-7f70b72edac4
md"""
## Only Edge Input
"""

# ╔═╡ c2cca18a-1434-464f-b774-06f217d00271
let
begin
  z₀ = [fill(x0, size(sys.A, 1)); u0]
  sys_d, K_d = synthesize(sys, hd, Dcₑ)

  xds, uds = unzip([simulate(sys_d, Hd, z₀, K_uncertain, K_d, σₑ, μₑ) for _ in 1:N])
  xds = [[xd_i[1:2] for xd_i in xd] for xd in xds]
  uds = [[ud_i[1] for ud_i in ud] for ud in uds]
end

begin
  #rel_dev_trajs = [[(1 .- (xds[i][k] ./ xc[1+(k-1)*floor(Int,hd/hc)])) for k in 1:Hd] for i in 1:N]
  dev_trajs = [[(xc[1+(k-1)*floor(Int, hd / hc)] .- xds[i][k]) for k in 1:Hd] for i in 1:N]
  dev₁_trajs = [[dev[1] for dev in dev_traj] for dev_traj in dev_trajs]
  uds₁ = [[udi[1] for udi in ud] for ud in uds]

  max_max_x₁ = maximum(xd -> maximum(xd -> abs(xd[1]), xd), xds)

  mean_mean_dev₁ = mean([mean(abs.(dev₁_traj)) for dev₁_traj in dev₁_trajs])
  max_max_dev₁ = maximum([maximum(abs.(dev₁_traj)) for dev₁_traj in dev₁_trajs])

  mean_rmse_dev₁ = mean([std(dev₁_traj) for dev₁_traj in dev₁_trajs])
  std_rmse_dev₁ = std([std(dev₁_traj) for dev₁_traj in dev₁_trajs])
  max_rmse_dev₁ = maximum([std(dev₁_traj) for dev₁_traj in dev₁_trajs])

  mean_mean_u₁ = mean([mean(abs.(ud₁)) for ud₁ in uds₁])
  std_mean_u₁ = std([mean(abs.(ud₁)) for ud₁ in uds₁])
  max_max_u₁ = maximum([maximum(abs.(ud₁)) for ud₁ in uds₁])

  convergences = [first_convergence([0.0, 0.0], xds[i], threshold=1e-2) for i in 1:N]
  mean_convergence_time = mean(filter(!isnothing, convergences)) * hd

  max_xc₁ = maximum(xc -> abs(xc[1]), xc)
  max_uc₁ = maximum(u -> abs(u[1]), uc)
end

begin
  println("mean_rmse_dev₁	std_rmse_dev₁	mean_mean_u₁	std_mean_u₁")
  println("$mean_rmse_dev₁	$std_rmse_dev₁	$mean_mean_u₁	$std_mean_u₁")
  println("")
  println("max_max_x₁	max_xc₁	max_max_u₁	max_uc₁")
  println("$max_max_x₁	$max_xc₁	$max_max_u₁	$max_uc₁")
  println("")
  println("mean_convergence_time")
  println("$mean_convergence_time")
 
  plot_trajectories(xds, xc, hd, hc, T), plot(1:Hd, dev₁_trajs[1], lab="\$\\Delta x_1\$", lw=2)
end
end

# ╔═╡ 86014118-222d-4cbe-b4ce-b90c6e6d9078
md"""
## Only Cloud Input
"""

# ╔═╡ 68b22a80-d58b-47a5-ad16-83591913839b
let
begin
  z₀ = [fill(x0, size(sys.A, 1) * (n + 1)); u0]
  sys_d, K_d = synthesize(sys, hd, Dcₔ)

  xds, uds = unzip([simulate(sys_d, Hd, z₀, K_uncertain, K_d, σₔ, μₔ) for _ in 1:N])
  xds = [[xd_i[1:2] for xd_i in xd] for xd in xds]
  uds = [[ud_i[1] for ud_i in ud] for ud in uds]
end

begin
  #rel_dev_trajs = [[(1 .- (xds[i][k] ./ xc[1+(k-1)*floor(Int,hd/hc)])) for k in 1:Hd] for i in 1:N]
  dev_trajs = [[(xc[1+(k-1)*floor(Int, hd / hc)] .- xds[i][k]) for k in 1:Hd] for i in 1:N]
  dev₁_trajs = [[dev[1] for dev in dev_traj] for dev_traj in dev_trajs]
  uds₁ = [[udi[1] for udi in ud] for ud in uds]

  max_max_x₁ = maximum(xd -> maximum(xd -> abs(xd[1]), xd), xds)

  mean_mean_dev₁ = mean([mean(abs.(dev₁_traj)) for dev₁_traj in dev₁_trajs])
  max_max_dev₁ = maximum([maximum(abs.(dev₁_traj)) for dev₁_traj in dev₁_trajs])

  mean_rmse_dev₁ = mean([std(dev₁_traj) for dev₁_traj in dev₁_trajs])
  std_rmse_dev₁ = std([std(dev₁_traj) for dev₁_traj in dev₁_trajs])
  max_rmse_dev₁ = maximum([std(dev₁_traj) for dev₁_traj in dev₁_trajs])

  mean_mean_u₁ = mean([mean(abs.(ud₁)) for ud₁ in uds₁])
  std_mean_u₁ = std([mean(abs.(ud₁)) for ud₁ in uds₁])
  max_max_u₁ = maximum([maximum(abs.(ud₁)) for ud₁ in uds₁])

  convergences = [first_convergence([0.0, 0.0], xds[i], threshold=1e-2) for i in 1:N]
  mean_convergence_time = mean(filter(!isnothing, convergences)) * hd
  
  max_xc₁ = maximum(xc -> abs(xc[1]), xc)
  max_uc₁ = maximum(u -> abs(u[1]), uc)
end

begin
  println("mean_rmse_dev₁	std_rmse_dev₁	mean_mean_u₁	std_mean_u₁")
  println("$mean_rmse_dev₁	$std_rmse_dev₁	$mean_mean_u₁	$std_mean_u₁")
  println("")
  println("max_max_x₁	max_xc₁	max_max_u₁	max_uc₁")
  println("$max_max_x₁	$max_xc₁	$max_max_u₁	$max_uc₁")
  println("")
  println("mean_convergence_time")
  println("$mean_convergence_time")

  plot_trajectories(xds, xc, hd, hc, T), plot(1:Hd, dev₁_trajs[1], lab="\$\\Delta x_1\$", lw=2)
end
end

# ╔═╡ afa272df-acd5-4df4-9f96-b000869742e9
md"""
## Combined Edge and Cloud Input
"""

# ╔═╡ a1bba739-9095-4708-92fb-ffef446dd315
let
begin
  z₀ = [fill(x0, size(sys.A, 1) * (n + 1)); u0; u0]
  sys_d, K_d = synthesize(sys, hd, Dcₑ, Dcₔ, α)

  if use_pattern
    # Create pattern based on selection
    pattern = if pattern_type == :every_3
      create_pattern(:every_n, 3, Hd)
    elseif pattern_type == :every_5
      create_pattern(:every_n, 5, Hd)
    elseif pattern_type == :alternating
      create_pattern(:alternating, 1, Hd)
    elseif pattern_type == :burst
      create_pattern(:burst, 3, Hd)
    else # :always
      fill(true, Hd)
    end
    
    # Run simulations with pattern
    sims_with_pattern = []
    for i in 1:N
      reset_cloud_state!(pattern)
      x, u, cloud_calls = simulate_with_pattern(
        sys_d, Hd, z₀, 
        (K) -> -K_uncertain_with_pattern(K, σₑ, σₔ, μₑ, μₔ), 
        pattern, K_d
      )
      push!(sims_with_pattern, (x=x, u=u, cloud_calls=cloud_calls))
    end
    
    xds = [[sim.x[k][1:2] for k in 1:Hd+1] for sim in sims_with_pattern]
    uds = [[sim.u[k][1] for k in 1:Hd] for sim in sims_with_pattern]
    cloud_usage_per_sim = [sum(sim.cloud_calls) / length(sim.cloud_calls) for sim in sims_with_pattern]
  else
    # Original simulation without pattern
    xds, uds = unzip([simulate(sys_d, Hd, z₀, K_uncertain, K_d, σₑ, σₔ, μₑ, μₔ) for _ in 1:N])
    xds = [[xd_i[1:2] for xd_i in xd] for xd in xds]
    uds = [[ud_i[1] for ud_i in ud] for ud in uds]
    cloud_usage_per_sim = fill(1.0, N)  # 100% usage for baseline
  end
end

begin
  #rel_dev_trajs = [[(1 .- (xds[i][k] ./ xc[1+(k-1)*floor(Int,hd/hc)])) for k in 1:Hd] for i in 1:N]
  dev_trajs = [[(xc[1+(k-1)*floor(Int, hd / hc)] .- xds[i][k]) for k in 1:Hd] for i in 1:N]
  dev₁_trajs = [[dev[1] for dev in dev_traj] for dev_traj in dev_trajs]
  uds₁ = [[udi[1] for udi in ud] for ud in uds]

  max_max_x₁ = maximum(xd -> maximum(xd -> abs(xd[1]), xd), xds)

  mean_mean_dev₁ = mean([mean(abs.(dev₁_traj)) for dev₁_traj in dev₁_trajs])
  max_max_dev₁ = maximum([maximum(abs.(dev₁_traj)) for dev₁_traj in dev₁_trajs])

  mean_rmse_dev₁ = mean([std(dev₁_traj) for dev₁_traj in dev₁_trajs])
  std_rmse_dev₁ = std([std(dev₁_traj) for dev₁_traj in dev₁_trajs])
  max_rmse_dev₁ = maximum([std(dev₁_traj) for dev₁_traj in dev₁_trajs])

  mean_mean_u₁ = mean([mean(abs.(ud₁)) for ud₁ in uds₁])
  std_mean_u₁ = std([mean(abs.(ud₁)) for ud₁ in uds₁])
  max_max_u₁ = maximum([maximum(abs.(ud₁)) for ud₁ in uds₁])

  convergences = [first_convergence([0.0, 0.0], xds[i], threshold=1e-2) for i in 1:N]
  mean_convergence_time = mean(filter(!isnothing, convergences)) * hd

  max_xc₁ = maximum(xc -> abs(xc[1]), xc)
  max_uc₁ = maximum(u -> abs(u[1]), uc)
  
  # Calculate cloud usage statistics
  mean_cloud_usage = mean(cloud_usage_per_sim)
end

begin
  println("mean_rmse_dev₁	std_rmse_dev₁	mean_mean_u₁	std_mean_u₁")
  println("$mean_rmse_dev₁	$std_rmse_dev₁	$mean_mean_u₁	$std_mean_u₁")
  println("")
  println("max_max_x₁	max_xc₁	max_max_u₁	max_uc₁")
  println("$max_max_x₁	$max_xc₁	$max_max_u₁	$max_uc₁")
  println("")
  println("mean_convergence_time")
  println("$mean_convergence_time")
  println("")
  if use_pattern
    println("Pattern: $pattern_type")
    println("Average cloud usage: $(round(mean_cloud_usage*100, digits=1))%")
    println("Cloud calls saved: $(round((1-mean_cloud_usage)*100, digits=1))%")
  else
    println("No pattern (baseline): 100% cloud usage")
  end

  plot_trajectories(xds, xc, hd, hc, T), plot(1:Hd, dev₁_trajs[1], lab="\$\\Delta x_1\$", lw=2)
end
end

# ╔═╡ c147b4b5-f8a2-41cf-81bb-36b91d8bff02
md"""
# Miscellaneous
"""

# ╔═╡ ad0f8ae3-ffcd-416f-80a2-7a80483370a0
#println("Trajectories that failed to converge:\n", [i for i in 1:N if isnothing(first_convergence([0.0, 0.0], xds[i], threshold=1e-2))])

# ╔═╡ Cell order:
# ╟─78de028c-1eb1-4120-a3c5-455754ffa9fb
# ╠═6d3ba880-d5f7-4cdf-83db-fd321031f867
# ╟─08bed08d-7ce8-4f07-b055-c1e5b9e33ade
# ╟─cb10d46e-378a-4726-90ea-e1f4b4be796f
# ╟─806e92e1-4ec6-41fd-b36e-6e018366a3ad
# ╟─3cd33b19-87de-4280-8a5f-73f071c08c4b
# ╠═ca5f1534-4201-4dab-a917-9d0d15b0f13d
# ╟─f73455e6-e275-4b02-93fe-cb311a60fdc4
# ╠═565778df-82b2-448d-a6bd-626d8fe7fc31
# ╠═3635e9ac-8429-49bf-93dd-96eec97b807f
# ╠═9e2f99ea-b711-492f-915d-4981325856e7
# ╠═ac159d66-9878-4aca-aa88-0dd576481010
# ╠═24abfc73-8ff4-4a2b-b377-78c134fea835
# ╠═8f06880f-0046-4569-a790-19b03988f36a
# ╠═f421fe0b-b121-4c74-9ea2-b45c328759b6
# ╟─20d653a3-9489-4671-9432-ddad7e83bc8a
# ╟─b6f3ab08-0c81-40aa-af99-e5f1c20cc318
# ╠═f4ade97a-8c5c-11f0-3702-f71726f5ddcf
# ╠═f4ade9c0-8c5c-11f0-0c3e-cfaa5ce49618
# ╠═f4ade9f2-8c5c-11f0-2e93-a7cec68bc153
# ╠═0d3bfeca-b728-466a-a8c9-4b4187072d55
# ╠═2d2f7f38-fe61-44d4-b3a4-0bd584da7c1a
# ╠═f4adea9c-8c5c-11f0-11f9-b7714329f8d8
# ╠═f4adead8-8c5c-11f0-350b-a55cce040ff2
# ╠═e9b3e724-0703-4aec-a8be-1af5da0a9ebe
# ╠═cb49ecee-ff53-4fa2-98be-e752885de5e2
# ╠═51add47f-1c67-4ac3-a3a2-d5d1f870c1a7
# ╠═672d6769-0077-4c3a-9991-7f70b72edac4
# ╠═c2cca18a-1434-464f-b774-06f217d00271
# ╠═86014118-222d-4cbe-b4ce-b90c6e6d9078
# ╠═68b22a80-d58b-47a5-ad16-83591913839b
# ╠═afa272df-acd5-4df4-9f96-b000869742e9
# ╠═a1bba739-9095-4708-92fb-ffef446dd315
# ╠═c147b4b5-f8a2-41cf-81bb-36b91d8bff02
# ╠═ad0f8ae3-ffcd-416f-80a2-7a80483370a0
