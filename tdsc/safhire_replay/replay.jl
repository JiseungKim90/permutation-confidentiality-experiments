# Replay captured simulator sessions through the public Safhire implementation.
# Usage: julia --project=SAFHIRE replay.jl SAFHIRE_DIR DATA_DIR MODE   (MODE = clear | fhe)
# Only change to Safhire: the projection shortcut takes a stride argument
# (Safhire hard-codes 2), so a scaled identity shortcut uses stride 1.
using Printf, FFTW, Primes, CSV, DataFrames, LinearAlgebra, Tullio, LoopVectorization, NNlib, Permutations

const SAF = ARGS[1]
const DATA = ARGS[2]
const MODE = ARGS[3]

include(joinpath(SAF, "src/Types.jl"))
include(joinpath(SAF, "src/Constants.jl"))
include(joinpath(SAF, "src/utils/BaseFunctions.jl"))
include(joinpath(SAF, "src/utils/Operations.jl"))
include(joinpath(SAF, "src/utils/Encryption.jl"))
include(joinpath(SAF, "src/utils/KeySwitches.jl"))
include(joinpath(SAF, "src/PartialTraces.jl"))
include(joinpath(SAF, "src/Packing.jl"))
include(joinpath(SAF, "src/Server.jl"))
include(joinpath(SAF, "src/ServerMultiThreaded.jl"))
include(joinpath(SAF, "src/Client.jl"))
BLAS.set_num_threads(1)

include(joinpath(DATA, "model_meta.jl"))
include(joinpath(DATA, "sessions_meta.jl"))

readbin(name, T, n) = (v = Vector{T}(undef, n); open(io -> read!(io, v), joinpath(DATA, name)); v)

# Safhire's multithreaded layer with one change: projection stride is a parameter.
function p050_layer(a_rlwe_in, b_rlwe_in, a_rlwe_in_unpacked, b_rlwe_in_unpacked,
                    a_rlwe_residual::Ref, b_rlwe_residual::Ref, input_shape, kernel, stride, padding, bias;
                    unshuffle=nothing, shuffle=nothing, extract_level=2, tag=nothing,
                    projection_kernel=nothing, proj_stride=2)
    H, W, C_in, B = input_shape
    input_size = prod(input_shape)
    multi_threaded_fill_zeros!(a_rlwe_in_unpacked)
    multi_threaded_fill_zeros!(b_rlwe_in_unpacked)
    if isnothing(unshuffle)
        unshuffle = Permutation(prod(input_shape))
    end
    multi_threaded_partial_extract_trace!(a_rlwe_in_unpacked, b_rlwe_in_unpacked,
        a_rlwe_in, b_rlwe_in, input_size, unshuffle, extract_level=extract_level)
    a_rlwe_in_unpacked = unshuffle_input(a_rlwe_in_unpacked, unshuffle)
    b_rlwe_in_unpacked = unshuffle_input(b_rlwe_in_unpacked, unshuffle)
    a_T = Matrix{Float64}(undef, input_size, M); b_T = Matrix{Float64}(undef, input_size, M)
    simd_blocked_transpose!(a_T, a_rlwe_in_unpacked); simd_blocked_transpose!(b_T, b_rlwe_in_unpacked)
    a_T = reshape(a_T, (H, W, C_in, M*B)); b_T = reshape(b_T, (H, W, C_in, M*B))
    if tag == "residual_projection"
        a_rlwe_residual[], b_rlwe_residual[] = multi_threaded_rlwe_conv(a_T, b_T, projection_kernel, proj_stride, 0)
    end
    a_o, b_o = multi_threaded_rlwe_conv(a_T, b_T, kernel, stride, padding)
    if tag == "residual_add"
        a_o .+= a_rlwe_residual[]; b_o .+= b_rlwe_residual[]
    end
    H_out, W_out, C_out, BM = size(a_o)
    output_size = BM * H_out * W_out * C_out ÷ M
    a_o = reshape(a_o, (output_size, M)); b_o = reshape(b_o, (output_size, M))
    a_u = Matrix{Float64}(undef, M, output_size); b_u = Matrix{Float64}(undef, M, output_size)
    simd_blocked_transpose!(a_u, a_o); simd_blocked_transpose!(b_u, b_o)
    a_u = shuffle_output(a_u, shuffle); b_u = shuffle_output(b_u, shuffle)
    a_out, b_out = layer_optimal_fast_packing(a_u, b_u, β, array_FFT_ksk_s_prime_to_s, g, D, l; start_trace=extract_level)
    add_bias!(b_out, vec(bias), shuffle, output_size)
    return a_out, b_out
end

# Clear reference with the same conventions (NNlib conv, Safhire permutations).
function clear_round(x_s, unshuffle, spec, K, bias_s, P, residual::Ref)
    n_in = prod(spec.in)
    canon = zeros(Int64, n_in)
    if isempty(unshuffle)
        canon .= x_s
    else
        canon[unshuffle] .= x_s
    end
    X = reshape(Float64.(canon), spec.in)
    if spec.tag == "residual_projection"
        residual[] = conv(X, P; stride=(spec.proj_stride, spec.proj_stride), pad=(0, 0))
    end
    Y = conv(X, K; stride=(spec.stride, spec.stride), pad=(spec.pad, spec.pad))
    if spec.tag == "residual_add"
        Y .+= residual[]
    end
    return round.(Int64, vec(Y)) .+ bias_s
end

centered(v) = mod(v + p ÷ 2, p) - p ÷ 2

specs = Dict(s.r => s for s in P050_ROUNDS)
kern = Dict(s.r => reshape(readbin(@sprintf("r%02d_K.bin", s.r), Float64, s.k*s.k*s.in[3]*s.cout), (s.k, s.k, s.in[3], s.cout)) for s in P050_ROUNDS)
proj = Dict(s.r => (s.proj == "" ? nothing : reshape(readbin(s.proj, Float64, prod(s.proj_shape)), s.proj_shape)) for s in P050_ROUNDS)
biases = Dict(s.r => readbin(@sprintf("r%02d_bias.bin", s.r), Int64, prod(s.out)) for s in P050_ROUNDS)

let
    n_rounds = 0; n_compared = 0; n_mismatch = 0; max_abs = 0; t_total = 0.0
    max_in = maximum(prod(s.in) for s in P050_ROUNDS)
    a_buf = zeros(M, max_in); b_buf = zeros(M, max_in)
    for sess in P050_SESSIONS
        res_clear = Ref{Any}(nothing)
        a_res = Ref{Union{Nothing, Array{Float64}}}(nothing); b_res = Ref{Union{Nothing, Array{Float64}}}(nothing)
        prev_shuffle = nothing
        for ent in sess.rounds
            spec = specs[ent.r]
            n_in = prod(spec.in); n_out = prod(spec.out)
            x = readbin(ent.base * "_msg.bin", Int64, n_in)
            unsh = ent.r == 0 ? Int64[] : readbin(ent.base * "_unshuffle.bin", Int64, n_in)
            sh = readbin(ent.base * "_shuffle.bin", Int64, n_out)
            max_abs = max(max_abs, maximum(abs.(x)))
            if MODE == "clear"
                canon = clear_round(x, unsh, spec, kern[ent.r], biases[ent.r], proj[ent.r], res_clear)
                got = canon[sh]
            else
                t = @elapsed begin
                    a_in, b_in = encrypt_pows_input_vec_to_rlwe(Float64.(x) ./ p, n_in, FFT_Key_RLWE, σ_RLWE; trace_level=2)
                    a_out, b_out = p050_layer(a_in, b_in, view(a_buf, :, 1:n_in), view(b_buf, :, 1:n_in), a_res, b_res,
                        spec.in, kern[ent.r], spec.stride, spec.pad, Float64.(biases[ent.r]) ./ p;
                        unshuffle = ent.r == 0 ? nothing : Permutation(unsh), shuffle = Permutation(sh),
                        extract_level=2, tag=spec.tag, projection_kernel=proj[ent.r], proj_stride=spec.proj_stride)
                    out = decrypt_output(a_out, b_out, n_out, FFT_Key_RLWE, β)
                end
                t_total += t
                got = centered.(round.(Int64, p .* out))
            end
            n_rounds += 1
            if ent.reply
                want = readbin(ent.base * "_reply.bin", Int64, n_out)
                n_compared += 1
                if got != want
                    n_mismatch += 1
                    bad = findfirst(got .!= want)
                    println("MISMATCH ", sess.tag, " round ", ent.r, " slot ", bad, " got ", got[bad], " want ", want[bad])
                end
            end
        end
    end
    println("RESULT mode=", MODE, " sessions=", length(P050_SESSIONS), " rounds=", n_rounds,
            " compared=", n_compared, " mismatched=", n_mismatch, " max_abs_message=", max_abs,
            " fhe_seconds=", round(t_total, digits=1))
end
