using FFTW, LinearAlgebra

function DeltaLobattoIIIC2(z)
    return [1    1-2*z
           -1    1]
end

function DeltaLobattoIIIC3(z)
    return [3   4   -1-6*z
           -1   0    1
            1  -4    3]
end

function DeltaLobattoIIIC4(z)
    a = √5
    return [6              (5/2)*(1+a)   -(5/2)*(-1+a)   1-12*z
            (1/2)*(-1-a)   0              a               (1/2)*(1-a)
            (1/2)*(-1+a)  -a              0               (1/2)*(1+a)
           -1              (5/2)*(-1+a)  -(5/2)*(1+a)     6]
end

function convw_rk(N, T, RK, Ks::Function)
    dt = T / N

    if RK == 2
        s = 2
        A = [1/2 -1/2; 1/2 1/2]
        b = [1/2, 1/2]
        c = [0, 1]
        genfunc = "LobattoIIIC2"
    elseif RK == 3
        s = 3
        A = [1/6 -1/3 1/6; 1/6 5/12 -1/12; 1/6 2/3 1/6]
        b = [1/6, 2/3, 1/6]
        c = [0, 1/2, 1]
        genfunc = "LobattoIIIC3"
    elseif RK == 4
        s = 4
        A = [1/12  -√5/12       √5/12      -1/12;
             1/12   1/4         (10-7*√5)/60  √5/60;
             1/12  (10+7*√5)/60  1/4         -√5/60;
             1/12   5/12         5/12          1/12]
        b = [1/12, 5/12, 5/12, 1/12]
        c = [0, (5-√5)/10, (5+√5)/10, 1]
        genfunc = "LobattoIIIC4"
    else
        error("RK must be 2, 3, or 4")
    end

    Nmax = Int(2^ceil(log2(3 * N)))

    λ = 1e-15^(1 / (2 * Nmax))
    kv = 0:Nmax-1
    xi = λ * exp.(im * 2π * kv / Nmax)

    omegalong = zeros(ComplexF64, s, s, Nmax)
    omega = zeros(ComplexF64, s, s, N + 1)

    for ll in 1:Nmax
        DV = getfield(@__MODULE__, Symbol("Delta", genfunc))(xi[ll])
        D, V = eigen(DV)
        omegalong[:, :, ll] = V * diagm(Ks.(D / dt)) * inv(V)
    end

    for kk in 1:s
        for jj in 1:s
            omegaV = fft(omegalong[kk, jj, :])
            omega[kk, jj, :] = λ .^ (-kv[1:N+1]) .* omegaV[1:N+1] / Nmax
        end
    end

    return real(omega), c, b
end
