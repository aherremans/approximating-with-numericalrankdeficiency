%% Exact (arbitrary-precision) benchmarks for comparison.pdf
% (1) least squares in the exact basis, solved in (practically) exact arithmetic; 
%     stopped as soon as the error drops below 1e-16.
% (2) least squares in the rounded basis, in (practically) exact arithmetic: 
%     the exact basis and data are first rounded to double precision, and then the best approximation in the
%     rounded basis is computed exactly. This is the best numerical error in the numerical span.
%
% Requires the Symbolic Math Toolbox (vpa, sym). 

clear; clc;
m     = 1000;
nlist = 2:2:80;
nmax  = max(nlist);

err_ls   = nan(size(nlist));                    % (1) LS, exact basis
err_lsfl = nan(size(nlist));                    % (2) LS, rounded basis
savevars = {'nlist','err_ls','err_lsfl'};

digits(150);                                    % create the data with plenty of digits
j = vpa((0:m-1).');
x = -cos(vpa(pi)*j/(m-1));                      % Chebyshev points (second kind)
b = 1./(10 - 9*x);
z = exp(1i*vpa(pi)*x/2);

%% (1) least squares in exact basis, until converged to 1e-16
% The normal equations square the conditioning (kappa(A'*A) ~ 1e70 around n = 46), so many
% digits are needed: 120 digits give the correct error up to n = 48.

for t = 1:numel(nlist)
    n = nlist(t);
    A = z.^(-n:n);                              % m x (2n+1)
    c = (A'*A) \ (A'*b);                        % normal equations
    err_ls(t) = double(max(abs(b - A*c)));
    fprintf('LS      n = %3d   error = %.3e\n', n, err_ls(t));
    save('exactbenchmark.mat', savevars{:});
    if err_ls(t) < 1e-16, break; end
end

%% (2) least squares in the rounded basis
% Solve the least squares problem with the rounded data exactly.
% sigma_min(fl(A)) is about u, so kappa(fl(A)'*fl(A)) ~ 1e33 to 1e35: 100 digits are plenty.

Aexact = z.^(-nmax:nmax);                       % exact phi_k(x_j), k = -nmax..nmax
Afl = vpa(sym(double(Aexact),'f'));                        
bfl  = vpa(sym(double(b),'f'));

for t = 1:numel(nlist)
    n   = nlist(t);
    idx = nmax + 1 + (-n:n);                    % columns k = -n..n
    A   = Afl(:, idx);
    c   = (A'*A) \ (A'*bfl);
    err_lsfl(t) = double(max(abs(bfl - A*c)));
    fprintf('fl LS   n = %3d   error = %.3e\n', n, err_lsfl(t));
    save('exactbenchmark.mat', savevars{:});
end
