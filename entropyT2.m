%% ==========================================================================
%  Shannon Entropy (Position + Momentum) for the Inverse-Square-Root plus
%  Coulomb Potential radial wave function, solved via the Formula Method.
%
%     R_{n,L}(r) = Nn * r^(k4/2) * exp(-k5*sqrt(r)) * L_n^(2k4+2)(2*k5*sqrt(r))
%
%  Closed-form quantization (V(r) = -a/r - b/sqrt(r), a = Coulomb param,
%  b = inverse-square-root param):
%
%     E_{n,L} = -2*mu*b^2 / ( hbar^2 * [ n + 1/2 + sqrt((2L+1)^2 - 8*mu*a/hbar^2) ]^2 )
%     k4      = -1 + sqrt( (2L+1)^2 - 8*mu*a/hbar^2 )          [since 1+4L(L+1)=(2L+1)^2]
%     k5      = sqrt(-8*mu*E_{n,L}/hbar^2) = 4*mu*b / ( hbar^2 * D_{n,L} )
%     with    D_{n,L} = n + 1/2 + sqrt((2L+1)^2 - 8*mu*a/hbar^2)
%
%  Computes:
%     S_r = -int  rho(r)   ln rho(r)   dr,   rho(r)   = r^2 |R(r)|^2
%     S_p = -int  gamma(p) ln gamma(p) dp,   gamma(p) = p^2 |Phi(p)|^2
%           Phi(p) = sqrt(2/pi) * int_0^inf r^2 R(r) j_L(p r) dr
%
%  Verifies the Beckner-Bialynicki-Birula-Mycielski (BBM) inequality:
%           S_r + S_p  >=  3*(1 + ln(pi))  ~=  6.43419      [Shannon bound;
%  this differs from the Renyi-entropy bound in a Renyi table, which
%  depends on the Renyi order q and is NOT 3(1+ln pi)].
%% ==========================================================================

clear; clc; close all;

%% ---------------- 0. Natural units & fixed physical inputs -----------------
mu   = 1;      % reduced mass   (natural units: hbar = mu = 1)
hbar = 1;
a0   = 0.02;   % Coulomb potential parameter 'a' (FIXED); must satisfy
               % (2L+1)^2 > 8*mu*a0/hbar^2 for every L used below.

%% ---------------- 1. Grids (u = sqrt(r) substitution) ----------------------
% r = u^2, dr = 2u du. Resolves the exp(-k5*sqrt(r)) tail uniformly and
% avoids the r=0 endpoint -- important for weakly-bound (small b / large n
% or large L) states whose spatial spread is large.
Nu   = 2500;
umin = 1e-6;

Np   = 1500;
pmax = 60;
p    = linspace(1e-6, pmax, Np);

%% ---------------- 2. Scan grid: n, L, and delta(=b) -------------------------
deltaList = 0.01:0.01:0.10;     % this is 'b', the inverse-square-root strength
nList     = [1 2];              % radial quantum number  (ground, 1st excited)
Lvals     = [2 3];              % orbital angular momentum
BBM_bound = 3*(1 + log(pi));    % Shannon BBM lower bound (~6.43419)

resultsN  = [];  resultsL  = [];  resultsD  = [];
resultsSr = [];  resultsSp = [];  resultsST = [];  resultsOK = strings(0);

%% ---------------- 3. Main loop ---------------------------------------------
for n = nList
  for L = Lvals

    figR = figure('Name',sprintf('n=%d, L=%d : R(r) and Phi(p)',n,L), ...
                   'Position',[80 80 950 700]);
    plotIdx = 1;

    for delta = deltaList   % delta == b

        %% ---- exact closed-form physics ----
        [k4, k5] = physicsBlock(n, L, delta, a0, mu, hbar);
        alpha = 2*k4 + 2;

        %% ---- adaptive u-grid: enough e-foldings of exp(-k5*u) ----
        umax = max(20, 40/k5);
        u = linspace(umin, umax, Nu);
        w = 2*u;                       % Jacobian dr/du = 2u

        %% ---- Build & normalize R(r), expressed via u = sqrt(r) ----
        Lnu  = genLaguerre(n, alpha, 2*k5*u);
        Rraw = (u.^k4) .* exp(-k5*u) .* Lnu;

        rho_raw = (u.^4) .* Rraw.^2;                % = r^2 R(r)^2 (unnormalized)
        normR2  = trapz(u, w .* rho_raw);
        Nn      = 1/sqrt(normR2);
        R       = Nn * Rraw;
        rho     = (u.^4) .* R.^2;

        checkR = trapz(u, w.*rho);
        if abs(checkR-1) > 1e-3
            warning('n=%d,L=%d,delta=%.2f: position norm=%.4f (increase umax/Nu)', n,L,delta,checkR);
        end

        %% ---- Position-space Shannon entropy ----
        Sr = -trapz(u, w .* rho .* log(rho + eps));

        %% ---- Momentum-space wave function: vectorized Hankel transform ----
        J = sphBessel(p(:) * (u.^2), L);             % Np x Nu matrix
        integrand = 2*(u.^5) .* R;                    % 1 x Nu row
        PhiRaw = sqrt(2/pi) * trapz(u, J .* integrand, 2)';   % 1 x Np

        normP2 = trapz(p, p.^2 .* PhiRaw.^2);
        NnP    = 1/sqrt(normP2);
        Phi    = NnP * PhiRaw;
        gam    = p.^2 .* Phi.^2;

        checkP = trapz(p, gam);
        if abs(checkP-1) > 1e-3
            warning('n=%d,L=%d,delta=%.2f: momentum norm=%.4f (increase pmax/Np)', n,L,delta,checkP);
        end

        %% ---- Momentum-space Shannon entropy ----
        Sp = -trapz(p, gam .* log(gam + eps));

        %% ---- Totals & BBM check ----
        ST = Sr + Sp;
        okFlag = ST >= BBM_bound;

        resultsN(end+1)  = n;      %#ok<*SAGROW>
        resultsL(end+1)  = L;
        resultsD(end+1)  = delta;
        resultsSr(end+1) = Sr;
        resultsSp(end+1) = Sp;
        resultsST(end+1) = ST;
        resultsOK(end+1) = string(okFlag);

        %% ---- Wavefunction/density figures for a readable subset of delta ----
        if any(abs(delta-[0.02 0.05 0.10]) < 1e-9)
            r = u.^2;

            figure(figR);
            subplot(3,2,plotIdx);
            plot(r, R, 'LineWidth',1.4);
            xlabel('r'); ylabel('R(r)');
            title(sprintf('\\delta=b=%.2f : R(r)',delta)); grid on;

            subplot(3,2,plotIdx+1);
            plot(p, Phi, 'LineWidth',1.4,'Color',[0.85 0.33 0.10]);
            xlabel('p'); ylabel('\Phi(p)');
            title(sprintf('\\delta=b=%.2f : \\Phi(p)',delta)); grid on;

            plotIdx = plotIdx + 2;
        end
    end
  end
end

%% ---------------- 4. Assemble & display results table ----------------------
T = table(resultsN', resultsL', resultsD', resultsSr', resultsSp', resultsST', resultsOK', ...
    'VariableNames', {'n','L','delta','S_r','S_p','S_T','BBM_OK'});
disp(T);
fprintf('Shannon BBM bound: S_r + S_p >= %.5f\n', BBM_bound);

writetable(T, fullfile(pwd,'shannon_entropy_table.csv'));

%% ---------------- 5. Table rendered as its own figure -----------------------
fT = figure('Name','Shannon Entropy Table','Position',[150 150 700 620]);
uit = uitable(fT, 'Data', table2cell(T), ...
    'ColumnName', {'n','L','delta','S_r','S_p','S_T', sprintf('S_T>=%.5f',BBM_bound)}, ...
    'Units','normalized','Position',[0 0 1 1]);
uit.ColumnWidth = {30 30 55 85 85 85 130};

%% ---------------- 6. Entropy vs delta, grid over (n,L) ----------------------
figure('Name','Entropy vs delta by (n,L)','Position',[200 200 950 750]);
panel = 1;
for n = nList
  for L = Lvals
    idx = (resultsN==n) & (resultsL==L);
    subplot(numel(nList), numel(Lvals), panel);
    plot(resultsD(idx), resultsSr(idx), '-o', 'LineWidth',1.5); hold on;
    plot(resultsD(idx), resultsSp(idx), '-s', 'LineWidth',1.5);
    plot(resultsD(idx), resultsST(idx), '-^', 'LineWidth',1.5);
    yline(BBM_bound, '--k', 'BBM bound');
    xlabel('\delta (=b)'); ylabel('Entropy');
    legend('S_r','S_p','S_T','Location','best');
    title(sprintf('n=%d, L=%d', n, L)); grid on;
    panel = panel + 1;
  end
end

%% ==========================================================================
%  LOCAL FUNCTIONS
%% ==========================================================================

function [k4,k5] = physicsBlock(n,L,delta,a,mu,hbar)
    % delta == b (inverse-square-root potential parameter, scanned)
    % a = Coulomb potential parameter (fixed)
    disc = (2*L+1)^2 - 8*mu*a/hbar^2;      % = 1 + 4L(L+1) - 8*mu*a/hbar^2
    if disc < 0
        error('Unphysical parameters: (2L+1)^2 - 8*mu*a/hbar^2 < 0 for L=%d, a=%.4f', L, a);
    end
    k4 = -1 + sqrt(disc);
    D  = n + 0.5 + sqrt(disc);
    k5 = 4*mu*delta/(hbar^2 * D);          % = sqrt(-8*mu*E_{n,L}/hbar^2)
end

function L = genLaguerre(n, alpha, x)
    % Generalized Laguerre polynomial L_n^(alpha)(x), vectorized in x,
    % via the standard stable three-term recurrence.
    L0 = ones(size(x));
    if n == 0, L = L0; return; end
    L1 = 1 + alpha - x;
    if n == 1, L = L1; return; end
    Lkm1 = L0; Lk = L1;
    for k = 1:n-1
        Lkp1 = ((2*k+1+alpha-x).*Lk - (k+alpha).*Lkm1) / (k+1);
        Lkm1 = Lk; Lk = Lkp1;
    end
    L = Lk;
end

function J = sphBessel(X, l)
    % Spherical Bessel function j_l(x), vectorized, safe as x -> 0.
    J = zeros(size(X));
    small = abs(X) < 1e-8;
    J(small) = double(l==0);              % j_l(0) = 1 if l=0, else 0
    x = X(~small);
    J(~small) = sqrt(pi./(2*x)) .* besselj(l+0.5, x);
end