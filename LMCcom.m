%% ==========================================================================
%  LMC Complexity & 3D BBM Compliant Analysis
%  System: Inverse-Square-Root plus Coulomb Potential (Formula Method)
%
%  ---------------------------------------------------------------------
%  WHAT CHANGED: entropy is now lifted from the refactored Shannon script
%  ---------------------------------------------------------------------
%  S_r, S_p, S_T (and the BBM check) are computed here with EXACTLY the
%  same logic as the standalone, refactored 3D Shannon-entropy script:
%  same adaptive radial cutoff (Rmax solved from the actual decay rate,
%  not a hard umax cap), same fast fixed-grid Hankel transform for the
%  momentum-space wavefunction (replacing the old log-u-grid dense-matrix
%  approach), and the same angular entropy Sang = angularEntropy(L) added
%  to both S_r and S_p. Nothing about the entropy calculation is
%  re-derived independently here - the position density rho(r) and
%  momentum density gam(p) are built once, Sr_3D/Sp_3D are computed from
%  them exactly as in the entropy script, and THEN the LMC quantities
%  (D_r, D_p, C_r, C_p, and their exponential-LMC counterparts) are
%  computed by continuing from those same rho/gam arrays - one pass,
%  not an entropy pass and a separate, potentially-inconsistent LMC pass.
%
%  Numerical background (same issue as the standalone entropy script):
%  the old `u_max = min(max(40,60/k5),100)` cap under-truncates slow-
%  decaying states (checked: for N=2,L=1,b=0.1 the wavefunction needs
%  u out to ~284 to reach 1e-12 of its own amplitude, not the u=100 it
%  was capped at), and the log-u-grid + dense Np x Nu Bessel matrix can't
%  resolve the oscillatory kernel j_L(p*r) at the large-r tail where that
%  truncated amplitude still lives. Both are replaced below with an
%  adaptive Rmax and a dedicated fixed uniform r-grid, looping over p.
%  A MomentumNormCheck diagnostic (should sit close to 1) is reported in
%  the table so the accuracy can be seen directly.
%  ---------------------------------------------------------------------
clear; clc; close all;

%% ---------------- 0. Natural units & fixed physical inputs -----------------
mu   = 1.0;
hbar = 1.0;
a    = 0.02;     % Coulomb parameter (Safe bound to avoid L=0 singularity)
Dim  = 3;
BBM_bound = Dim * (1 + log(pi)); % ~6.43419

%% ---------------- 1. Scan Grid & Preallocation ------------------------------
b_vec = 0.10:0.10:1.00;
NList = [1 2];

pairs = [];
for N_prin = NList
    for L = 0:(N_prin-1)
        pairs = [pairs; N_prin, L]; %#ok<AGROW>
    end
end
nPairs = size(pairs,1);
nB     = numel(b_vec);
nRows  = nPairs*nB;

resultsN     = zeros(nRows,1);
resultsL     = zeros(nRows,1);
resultsNr    = zeros(nRows,1);
resultsB     = zeros(nRows,1);
resultsSr    = zeros(nRows,1);
resultsSp    = zeros(nRows,1);
resultsST    = zeros(nRows,1);
resultsOK    = false(nRows,1);
resultsDr    = zeros(nRows,1);
resultsDp    = zeros(nRows,1);
resultsCr    = zeros(nRows,1);
resultsCrExp = zeros(nRows,1);
resultsCp    = zeros(nRows,1);
resultsCpExp = zeros(nRows,1);
resultsChk   = zeros(nRows,1);

fprintf('Starting 3D BBM Compliant LMC Calculations...\n');
fprintf('------------------------------------------------------------\n');
fprintf(' N | L | n_r |  b   |    3D S_r + S_p   | BBM Pass? | C_r (Linear) \n');
fprintf('------------------------------------------------------------\n');

%% ---------------- 2. Main Physics Loop --------------------------------------
row = 0;
tAll = tic;
for s = 1:nPairs
    N_prin = pairs(s,1); L = pairs(s,2); n_r = N_prin - L - 1;

    % ---- L-dependent loop invariants & angular entropy ----
    disc = (2*L + 1)^2 - (8 * mu * a / hbar^2);
    if disc < 0
        error('Unphysical parameters: (2L+1)^2 - 8*mu*a/hbar^2 < 0');
    end
    D_param = n_r + 0.5 + sqrt(disc);
    k4      = -1 + sqrt(disc);
    alpha   = 2 * k4 + 2;
    Sang    = angularEntropy(L);   % depends only on L, so computed once per (N,L)

    for i_b = 1:nB
        b = b_vec(i_b);
        row = row + 1;

        k5 = (4 * mu * b) / (hbar^2 * D_param);

        %% ---- Adaptive radial cutoff (same as the refactored entropy script) ----
        eps_decay = 1e-12;
        safety    = 1.5;
        Rmax  = safety*(log(1/eps_decay)/k5)^2;
        u_max = sqrt(Rmax);

        Rn_unnorm_fn = @(r) (r.^(k4/2)) .* exp(-k5 .* sqrt(r)) .* LaguerreGen(n_r, alpha, 2 * k5 .* sqrt(r));

        %% ---- Position space: build rho(r), Sr_3D (identical to the entropy script) ----
        Nu = 4000;
        u = logspace(-6, log10(u_max), Nu);
        w = 2*u;

        Rn_unnorm_u = Rn_unnorm_fn(u.^2);
        rho_raw = (u.^4) .* Rn_unnorm_u.^2;
        normR2  = trapz(u, w .* rho_raw);
        Rn      = (1/sqrt(normR2)) * Rn_unnorm_u;
        rho     = (u.^4) .* Rn.^2;

        Sr_rad = -trapz(u, w .* rho .* log(rho + eps));
        Sr_3D  = Sr_rad + Sang;   % Full 3D position Shannon entropy

        %% ---- Momentum space: fast fixed-grid Hankel transform, build gam(p), Sp_3D ----
        Rn_fn = @(r) (1/sqrt(normR2)) * Rn_unnorm_fn(r);
        [p, Phi, normChk] = momentum_wavefunction_fast(Rn_fn, L, Rmax);
        gam = p.^2 .* Phi.^2;

        Sp_rad = -trapz(p, gam .* log(gam + eps));
        Sp_3D  = Sp_rad + Sang;   % Full 3D momentum Shannon entropy

        %% ---- BBM bound check on total 3D entropy sum ----
        ST = Sr_3D + Sp_3D;
        okFlag = ST >= BBM_bound;

        %% ---- Continue the LMC calculation from the SAME rho(r), gam(p) ----
        Dr = trapz(u, w .* (rho.^2));
        Cr = Sr_3D * Dr;
        Cr_exp = exp(Sr_3D) * Dr;

        Dp = trapz(p, gam.^2);
        Cp = Sp_3D * Dp;
        Cp_exp = exp(Sp_3D) * Dp;

        %% ---- Store Results ----
        resultsN(row)     = N_prin;
        resultsL(row)     = L;
        resultsNr(row)    = n_r;
        resultsB(row)     = b;
        resultsSr(row)    = Sr_3D;
        resultsSp(row)    = Sp_3D;
        resultsST(row)    = ST;
        resultsOK(row)    = okFlag;
        resultsDr(row)    = Dr;
        resultsDp(row)    = Dp;
        resultsCr(row)    = Cr;
        resultsCrExp(row) = Cr_exp;
        resultsCp(row)    = Cp;
        resultsCpExp(row) = Cp_exp;
        resultsChk(row)   = normChk;

        fprintf(' %d | %d |  %d  | %4.1f |    %9.4f    |    %d    | %14.6f \n', ...
            N_prin, L, n_r, b, ST, okFlag, Cr);
    end
end
fprintf('------------------------------------------------------------\n');
fprintf('All %d combinations computed in %.1f s.\n\n', nRows, toc(tAll));

%% ---------------- 3. Assemble & Display Table -------------------------------
T = table(resultsN, resultsL, resultsNr, resultsB, ...
    resultsSr, resultsSp, resultsST, resultsOK, ...
    resultsDr, resultsDp, resultsCr, resultsCrExp, resultsCp, resultsCpExp, resultsChk, ...
    'VariableNames', {'N','L','n_r','b', ...
    'S_r_3D','S_p_3D','S_T','BBM_OK','D_r','D_p','C_r_Linear','C_r_Exp','C_p_Linear','C_p_Exp','MomentumNormCheck'});
disp(T);
fprintf('3D BBM bound: S_r + S_p >= %.5f\n', BBM_bound);
fprintf('MomentumNormCheck is an accuracy diagnostic (Integral[|Phi(p)|^2 p^2,dp] before renormalization); it should sit close to 1.0.\n\n');
writetable(T, fullfile(pwd,'LMC_3D_BBM_table.csv'));

%% ---------------- 4. Table Rendered as UI Figure -----------------------------
fT = uifigure('Name','LMC & 3D BBM Compliance Table','Position',[100 100 1250 400]);
uit = uitable(fT, 'Data', table2cell(T(:,1:14)), ...
    'ColumnName', {'N','L','n_r','b','S_r (3D)','S_p (3D)','S_T (Sr+Sp)','BBM Pass?','D_r','D_p','C_r (S*D)','C_r (e^S*D)', 'C_p (S*D)' , 'C_p (e^S*D)'}, ...
    'Units','normalized','Position',[0 0 1 1]);
uit.ColumnWidth = {30, 30, 35, 50, 75, 75, 95, 75, 75, 75, 85, 95, 85, 95};

exportapp(fT, 'LMC_Table.png');
% writetable(fT, 'LMC_fulltable.csv');
%% ---------------- 5. Trend Analysis & Verification Plots ---------------------
for k = 1:nPairs
    N_prin = pairs(k,1); L = pairs(k,2);
    idx = (resultsN==N_prin) & (resultsL==L);
    bb  = resultsB(idx);

    figure('Name', sprintf('N=%d, L=%d (n_r=%d): Inverse Trend & BBM Analysis', N_prin, L, N_prin-L-1), ...
           'Position',[120 120 1250 720]);

    subplot(2,3,1);
    plot(bb, resultsSr(idx), '-o', 'LineWidth',1.5, 'DisplayName','S_r^{(3D)}'); hold on;
    plot(bb, resultsSp(idx), '-s', 'LineWidth',1.5, 'DisplayName','S_p^{(3D)}');
    xlabel('b'); ylabel('3D Shannon entropy'); legend('Location','best');
    title('Entropies (Inverse Proportionality)'); grid on;

    % subplot(2,3,2);
    % plot(bb, resultsDr(idx), '-o', 'LineWidth',1.5, 'DisplayName','D_r'); hold on;
    % plot(bb, resultsDp(idx), '-s', 'LineWidth',1.5, 'DisplayName','D_p');
    % xlabel('b'); ylabel('Disequilibrium'); legend('Location','best');
    % title('Disequilibria'); grid on;

    % In your plotting section for Disequilibrium:
    subplot(2,3,2);
    semilogy(bb, resultsDr(idx), '-o', 'LineWidth', 1.5, 'DisplayName', 'D_r'); hold on;
    semilogy(bb, resultsDp(idx), '-s', 'LineWidth', 1.5, 'DisplayName', 'D_p');
    xlabel('b'); ylabel('Disequilibrium (Log Scale)'); legend('Location','best');
    title('Disequilibria'); grid on;

    % subplot(2,3,3);
    % plot(bb, resultsCr(idx), '-o', 'LineWidth',1.5, 'DisplayName','C_r = S_r D_r'); hold on;
    % plot(bb, resultsCp(idx), '-s', 'LineWidth',1.5, 'DisplayName','C_p = S_p D_p');
    % xlabel('b'); ylabel('LMC complexity (linear)'); legend('Location','best');
    % title('Linear LMC Complexity'); grid on;

    subplot(2,3,3);
    yyaxis left
    plot(bb, resultsCr(idx), '-o', 'LineWidth', 1.5);
    ylabel('C_r (Position)');

    yyaxis right
    plot(bb, resultsCp(idx), '-s', 'LineWidth', 1.5);
    ylabel('C_p (Momentum)');
    xlabel('b'); title('Linear LMC Complexity (Dual Axis)'); grid on;

    subplot(2,3,4);
    plot(bb, resultsST(idx), '-d', 'LineWidth',1.5, 'DisplayName','S_r^{(3D)}+S_p^{(3D)}'); hold on;
    yline(BBM_bound, 'k--', 'LineWidth',1.2, 'DisplayName', sprintf('3D BBM bound = %.3f', BBM_bound));
    xlabel('b'); ylabel('Entropy sum'); legend('Location','best');
    title('3D BBM Entropy Sum Verification'); grid on;

    subplot(2,3,5);
    plot(bb, resultsCr(idx).*resultsCp(idx), '-^', 'LineWidth',1.5, 'DisplayName','C_r \cdot C_p'); hold on;
    yline(1, 'k--', 'LineWidth',1.2, 'DisplayName','reference C = 1');
    xlabel('b'); ylabel('Position-momentum product'); legend('Location','best');
    title('Complexity Product Trend'); grid on;

    subplot(2,3,6);
    plot(bb, resultsCrExp(idx), '-o', 'LineWidth',1.5, 'DisplayName','C_r^{exp} = e^{S_r} D_r'); hold on;
    plot(bb, resultsCpExp(idx), '-s', 'LineWidth',1.5, 'DisplayName','C_p^{exp} = e^{S_p} D_p');
    yline(1, 'k--', 'LineWidth',1, 'DisplayName','reference C^{exp} = 1');
    xlabel('b'); ylabel('LMC complexity (exponential)'); legend('Location','best');
    title('Standard Continuous LMC'); grid on;
end

%% ==========================================================================
%  LOCAL FUNCTIONS
%% ==========================================================================
function Sang = angularEntropy(L)
    if L == 0
        Sang = log(4*pi);
        return;
    end
    theta = linspace(1e-6, pi-1e-6, 1000);
    sin_th = sin(theta);
    P = legendre(L, cos(theta));
    P0 = P(1, :);
    Y00_sq = ((2*L + 1) / (4*pi)) .* (P0.^2);
    integrand = Y00_sq .* log(Y00_sq + eps) .* sin_th;
    Sang = -2 * pi * trapz(theta, integrand);
end

function L_val = LaguerreGen(n, alpha, x)
    if n < 0
        L_val = zeros(size(x));
    elseif n == 0
        L_val = ones(size(x));
    elseif n == 1
        L_val = 1 + alpha - x;
    else
        L_prev2 = ones(size(x));
        L_prev1 = 1 + alpha - x;
        for k = 2:n
            L_val = ((2*k - 1 + alpha - x) .* L_prev1 - (k - 1 + alpha) .* L_prev2) / k;
            L_prev2 = L_prev1;
            L_prev1 = L_val;
        end
    end
end

function J = sphBessel(X, l)
    switch l
        case 0
            J = zeros(size(X));
            small = abs(X) < 1e-8;
            J(small) = 1;
            x = X(~small);
            J(~small) = sin(x) ./ x;
        case 1
            J = zeros(size(X));
            small = abs(X) < 1e-8;
            J(small) = 0;
            x = X(~small);
            J(~small) = sin(x)./x.^2 - cos(x)./x;
        case 2
            J = zeros(size(X));
            small = abs(X) < 1e-8;
            J(small) = 0;
            x = X(~small);
            J(~small) = (3./x.^3 - 1./x) .* sin(x) - (3./x.^2) .* cos(x);
        otherwise
            J = zeros(size(X));
            small = abs(X) < 1e-8;
            J(small) = double(l==0);
            x = X(~small);
            J(~small) = sqrt(pi./(2*x)) .* besselj(l+0.5, x);
    end
end

function [pGrid, Phi, normChk] = momentum_wavefunction_fast(Rn, L, Rmax)
% Fast, deterministic momentum-space wavefunction via a fixed UNIFORM
% radial-grid Fourier-Bessel (Hankel) transform - identical in method to
% the one in the refactored standalone Shannon-entropy script:
%   Phi(p) = sqrt(2/pi) * Integral[ Rn(r) j_L(p r) r^2, {r,0,Rmax} ]
% evaluated on one shared r-grid for the whole p-sweep, replacing the old
% log-u-grid dense-matrix approach that could not resolve j_L(p*r) at
% large r. Pmax is found adaptively: start modest, double until the
% momentum density |Phi(p)|^2 p^2 has decayed to a negligible fraction of
% its own peak. Phi is explicitly renormalized by its own computed norm;
% normChk (the pre-renormalization norm) is an accuracy diagnostic and
% should be close to 1.

    ppo      = 8;        % radial grid points per oscillation of j_L(p*r)
    Nr_cap   = 1.5e6;    % memory/runtime safety cap on the radial grid
    tail_tol = 1e-6;     % required decay of the momentum density at Pmax
    Np       = 600;      % number of momentum grid points

    Pmax = 3.0;
    for attempt = 1:6
        dr = (2*pi/Pmax)/ppo;
        Nr = min(Nr_cap, max(20000, ceil(Rmax/dr)));
        r  = linspace(1e-8, Rmax, Nr)';
        g  = Rn(r) .* r.^2;

        pGrid  = logspace(-4, log10(Pmax), Np)';
        PhiRaw = zeros(Np,1);
        for i = 1:Np
            jL = sphBessel(pGrid(i)*r, L);
            PhiRaw(i) = sqrt(2/pi) * trapz(r, g.*jL);
        end

        dens = PhiRaw.^2 .* pGrid.^2;
        if dens(end) < tail_tol*max(dens) || attempt == 6
            break;
        end
        Pmax = Pmax*2;
    end

    normP2 = trapz(pGrid, dens);
    Phi = PhiRaw / sqrt(normP2);
    normChk = normP2;
end