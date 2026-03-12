function Bagley_Torvik(f::Function)

function K(p)
p
end

function V(t,q)
-q + f(t)
end

return K, V
    
end
