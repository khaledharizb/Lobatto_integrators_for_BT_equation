function Bagley_Torvik(f::Function)
    K(p) = p
    V(t, q) = -q + f(t)
    return K, V
end
