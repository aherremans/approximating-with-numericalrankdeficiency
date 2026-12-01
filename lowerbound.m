%% eta and theta for the numerical span  (reproduces Table 1 of the paper)
%
% fl is applied to the real and imaginary part separately, with CHOP on its default
% settings (round to nearest): github.com/higham/chop   (CHOP is real-valued).
% The L2 inner products are evaluated by the trapezoidal rule on a grid with K/u points,
% which resolves the floating-point cells (see the convergence check below).
%
% Requirements: chop. The Symbolic Math Toolbox is only used for the exact kappa(T)
% (high-precision eigenvalues of the exact Gram matrix); without it kappa is printed as NaN.

Ns_half  = [5 10 15 20];   % half precision: N = 5, 10, 15, 20
K_half   = 250;            % grid points per unit of 1/u (K = 125 .. 2000 gives the same digits)
checkconv = true;          % rerun with K/2 and print the change in eta and theta
N_single = 5;              % single precision
K_single = 300;            % N = ceil(K/u) = 5e9 grid points, processed in chunks (slow)

fprintf('%-6s %3s %3s  %9s  %9s  %10s  %12s  %7s  %7s\n', ...
    'prec', 'N', 'n', 'u', 'grid', 'kappa(T)', 'min||e||/u', 'eta', 'theta');

%% half precision
for N = Ns_half
    res  = half_precision(N, K_half);
    kap  = kappa_exact(N);
    print_row('half', N, 2^-11, res, kap);
    if checkconv
        res2 = half_precision(N, K_half/2);
        fprintf('       convergence (K -> K/2): change in eta = %.1e, change in theta = %.1e\n', ...
            abs(res2.eta - res.eta), abs(res2.theta - res.theta));
    end
end

%% single precision, in chunks to reduce memory use
res = single_precision(N_single, K_single);
print_row('single', N_single, 2^-24, res, kappa_exact(N_single));

function res = half_precision(N, K)
    T = 2;   u = 2^-11;
    chop([], struct('format','h'));                      % half precision
    Ngrid = ceil(K/u);
    x = linspace(-1,1,Ngrid).';
    w = repmat(2/(Ngrid-1),Ngrid,1);  w([1 end]) = w([1 end])/2;   % trapezoid
    W = sqrt(w);                                         % <f,g> = (W.*f)'*(W.*g)

    E  = exp(1i*x*((-N:N)*pi/T));                        % phi_k, k = -N..N
    f  = 1./(10 - 9*x);
    nc = [1:N, N+2:2*N+1];                               % all k except k = 0 (the constant)
    Ee = chop(real(E(:,nc))) + 1i*chop(imag(E(:,nc)));   % fl(phi_k)
    Ap = W.*(Ee - E(:,nc));                              % P: perturbations, constant excluded
    Ar = W.*[E, f];                                      % R: phi (incl. constant) union {f}

    [Qr,~] = qr(Ar,0);
    [Qp,~] = qr(Ap,0);
    res.eta   = min(svd(Ap))/u;
    res.mine  = min(vecnorm(Ap))/u;
    res.theta = max(svd(Qr'*Qp));
    res.Ngrid = Ngrid;
end

function res = single_precision(N, K)
    T = 2;   u = 2^-24;   chunk = 1e6;
    chop([], struct('format','s'));                      % single precision
    nk = 2*N+1;                                          % number of phi_k, including the constant
    Ngrid = ceil(K/u);   h = 2/(Ngrid-1);
    nc = [1:N, N+2:2*N+1];                               % all k except k = 0
    Grr = zeros(nk+1);                                   % Gram of R = {phi_k, all k} union {f}
    Gpp = zeros(nk-1);                                   % Gram of P = {phi_k, k ~= 0}
    Grp = zeros(nk+1, nk-1);
    nchunks = ceil(Ngrid/chunk);

    for a = 1:chunk:Ngrid
        c = (a-1)/chunk + 1;
        if mod(c,100) == 1, fprintf('  chunk %d / %d\n', c, nchunks); end
        idx = a:min(a+chunk-1,Ngrid);
        xc  = -1 + (idx(:)-1)*h;
        wc  = repmat(h,numel(idx),1);                    % trapezoid
        if idx(1)   == 1,     wc(1)   = wc(1)/2;   end
        if idx(end) == Ngrid, wc(end) = wc(end)/2; end
        Wc = sqrt(wc);

        Ec  = exp(1i*xc*((-N:N)*pi/T));   fc = 1./(10 - 9*xc);
        Pc  = Ec(:,nc);                                        % nonconstant columns, for P
        Apc = Wc.*(chop(real(Pc)) + 1i*chop(imag(Pc)) - Pc);   % this chunk's contribution to P
        Arc = Wc.*[Ec, fc];                                    % this chunk's contribution to R

        Grr = Grr + Arc'*Arc;   Gpp = Gpp + Apc'*Apc;   Grp = Grp + Arc'*Apc;
    end
    Grr = (Grr+Grr')/2;   Gpp = (Gpp+Gpp')/2;            % Hermitian

    Rr = chol(Grr);   Rp = chol(Gpp);
    M  = Rr'\Grp/Rp;                                     % = Qr'*Qp

    res.mine  = min(sqrt(real(diag(Gpp))))/u;
    res.eta   = sqrt(min(real(eig(Gpp))))/u;
    res.theta = max(svd(M));
    res.Ngrid = Ngrid;
end

function kap = kappa_exact(N)
    try
        old = digits(60);   cleanup = onCleanup(@() digits(old));
        n = 2*N+1;
        G = vpa(zeros(n));
        for j = 1:n
            for k = 1:n
                d = j - k;
                if d == 0
                    G(j,k) = vpa(2);
                else
                    G(j,k) = 2*sin(vpa(d)*vpa(pi)/2)/(vpa(d)*vpa(pi)/2);
                end
            end
        end
        ev  = double(eig(G));
        kap = sqrt(max(ev)/min(ev));
    catch
        kap = NaN;                                       % needs the Symbolic Math Toolbox
    end
end

function print_row(prec, N, u, res, kap)
    fprintf('%-6s %3d %3d  %9.2e  %9.2e  %10.2e  %12.3f  %7.3f  %7.3g\n', ...
        prec, N, 2*N+1, u, res.Ngrid, kap, res.mine, res.eta, res.theta);
end
