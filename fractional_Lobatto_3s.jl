function LobattoIIIC_3s(q₀, p₀, α, N, T, W, c, b)
    h = T / N
    s = length(c)
    nodes = c

    function Basis(j, t)
        y = 1.0
        for i in 1:s
            if i != j
                y *= (t - nodes[i]) / (nodes[j] - nodes[i])
            end
        end
        return y
    end

    dBasis(j, t) = ForwardDiff.derivative(t -> Basis(j, t), t)

    lag = stack(map(j -> Basis.(j, c), 1:s), dims=1)
    dlag = stack(map(j -> dBasis.(j, c), 1:s), dims=1)

    Q(q, i) = sum(map(k -> q[k] * lag[k, i], 1:s))
    Qdot(q, i) = sum(map(k -> q[k] * dlag[k, i], 1:s)) / h

    f(t) = t^3 + 6t + (3.2 / gamma(0.5)) * t^2.5

    τ = (0:N) * h

    L(q, v) = (1/2) * v^2 - (1/2) * q^2
    ∂ᵥL(q, v) = v
    ∂ₓL(t, q, v) = -q + f(t)

    function DL(i, q, k)
        sum(map(a -> b[a] * ∂ᵥL(Q(q, a), Qdot(q, a)) * dlag[i, a] +
                     h * b[a] * ∂ₓL(τ[k] + h * c[a], Q(q, a), Qdot(q, a)) * lag[i, a], 1:s))
    end

    function DEL0!(F, x, q₀, p₀, k)
        X = vcat(q₀, x[1], x[2])
        F[1] = p₀ + DL(1, X, k) - b[1] * h^(1 - α) * W[1, :, 1]' * X
        F[2] = DL(2, X, k) - b[2] * h^(1 - α) * W[2, :, 1]' * X
    end

    init_guess = [q₀ + h * p₀ / 2, q₀ + h * p₀]

    r = nlsolve((F, x) -> DEL0!(F, x, q₀, p₀, 1), init_guess, autodiff=:forward, ftol=1e-14)

    function DEL!(F, x, q, k)
        X = vcat(q, x[1], x[2])
        qnew = vcat(q[end], x[1], x[2])
        Y = vcat(q[2], q[2], q)

        F[1] = DL(3, q[end-2:end], k - 2) + DL(1, qnew, k - 1) -
               b[1] * h^(1 - α) * sum(W[1, :, k-j]' * X[2j-1:2j+1] for j in 1:k-1) -
               b[3] * h^(1 - α) * sum(W[3, :, k-j]' * Y[2j-1:2j+1] for j in 1:k-1)

        F[2] = DL(2, qnew, k - 1) -
               b[2] * h^(1 - α) * sum(W[2, :, k-j]' * X[2j-1:2j+1] for j in 1:k-1)
    end

    q = Float64[q₀]
    append!(q, r.zero)

    for k in 3:N+1
        ini_guess = [q[end-1], q[end]]
        r = nlsolve((F, x) -> DEL!(F, x, q, k), ini_guess, autodiff=:forward, ftol=1e-16)
        append!(q, r.zero)
    end

    return q
end
