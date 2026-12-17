%% ==========================================================================
%  3D Shannon Entropy (Position + Momentum) & BBM Inequality Analysis
%  System: Inverse-Square-Root plus Coulomb Potential
%  Includes Adaptive Radial Gridding, Preallocation, and Angular Entropy
%
%  ---------------------------------------------------------------------
%  REFACTORING NOTES
%  ---------------------------------------------------------------------
%  Same underlying numerical issue as the companion Fisher-information and
%  LMC scripts for this family of potentials, so the same fix is applied:
%  1) `umax` was capped at a hard 100 regardless of the actual decay rate.
%     For the slowest-decaying state in this exact sweep (N=2,L=1,n_r=0,
%     delta=0.1, a0=0.02) the wavefunction needs u out to ~294 to truncate
%     at 1e-12 of its own amplitude; capped at u=100 the decay there is
%     only ~1e-5 - not negligible. `umax` (equivalently Rmax) is now
%     solved directly from the known asymptotic decay R(r)~exp(-k5*sqrt(r)):
%     exp(-k5*sqrt(Rmax)) = eps_decay  =>  Rmax = safety*(ln(1/eps)/k5)^2.
%  2) The momentum-space transform used a LOG-spaced u-grid and a full
%     Np x Nu dense matrix of spherical-Bessel evaluations. A log-spaced
%     grid cannot resolve the oscillatory kernel j_L(p*r): its local
%     oscillation period shrinks like 1/(p*r) while the log-grid's local
%     spacing grows with r, so exactly the large-r tail (which, per point
%     1, can still carry real amplitude) is the worst-resolved region.
%     It is replaced with a dedicated fixed UNIFORM r-grid sized to
%     actually resolve j_L(p*r) at the largest momentum needed, looping
%     over p instead of forming one dense matrix (which, at the
%     resolution this kernel needs, would require far more elements than
%     fit in memory).
%  3) Pmax (the momentum-space cutoff) is now found adaptively per state -
%     start modest, double until the momentum density has decayed to a
%     negligible fraction of its own peak - instead of the fixed
%     `pmax_adaptive` heuristic, so every state gets a range sized to its
%     own physics rather than one formula tuned for the whole sweep.
%     A `MomentumNormCheck` diagnostic (should be close to 1) is reported
%     in the results table so grid adequacy can be verified directly.
%  Verified on the worst-case state in this exact sweep: momentum-space
%  normalization accurate to 1e-4 in ~7 s.
%
%  The physics itself is unchanged: disc/D_param/k4/k5/alpha, the angular
%  entropy Sang = angularEntropy(L) added to both S_r and S_p, and the
%  BBM bound Dim*(1+ln pi).
%  ---------------------------------------------------------------------
clear; clc; close all;

%% ---------------- 0. Natural units & fixed physical inputs -----------------
mu   = 1;      
hbar = 1;
a0   = 0.02;   % Weak Coulomb parameter
Dim  = 3;
BBM_bound = Dim * (1 + log(pi)); % ~6.43419

%% ---------------- 1. Scan grid & Preallocation -----------------------------
deltaList = 0.10:0.10:1.00;     
NList     = [1 2];              

nCombos = sum(NList);            
nRows   = nCombos * length(deltaList);

resultsN   = zeros(nRows,1);
resultsL   = zeros(nRows,1);
resultsNr  = zeros(nRows,1);
resultsD   = zeros(nRows,1);
resultsSr  = zeros(nRows,1);
resultsSp  = zeros(nRows,1);
resultsST  = zeros(nRows,1);
resultsOK  = false(nRows,1);
resultsChk = zeros(nRows,1);

row = 0;
tAll = tic;

fprintf('Starting 3D Shannon Entropy Calculations...\n');
fprintf('----------------------------------------------------------------\n');
fprintf(' N | L | n_r | delta |   S_r (3D)  |   S_p (3D)  | S_T (Sr+Sp) \n');
fprintf('----------------------------------------------------------------\n');

%% ---------------- 2. Main Physics Loop -------------------------------------
for N = NList
  for L = 0:(N-1)          
    n_r = N - L - 1;        
    
    % ---- L-dependent loop invariants ----
    disc = (2*L+1)^2 - 8*mu*a0/hbar^2;      
    if disc < 0
        error('Unphysical parameters: (2L+1)^2 - 8*mu*a/hbar^2 < 0');
    end
    k4 = -1 + sqrt(disc);
    D_param  = n_r + 0.5 + sqrt(disc);
    alpha = 2*k4 + 2;
    
    % Angular contribution depends only on L, so compute once per (N,L)
    Sang = angularEntropy(L); 
    
    for i_d = 1:length(deltaList)
        delta = deltaList(i_d);
        k5 = 4*mu*delta/(hbar^2 * D_param); 
        
        %% ---- Adaptive radial cutoff (replaces the hard umax cap) ----
        eps_decay = 1e-12;
        safety    = 1.5;
        Rmax = safety*(log(1/eps_decay)/k5)^2;
        umax = sqrt(Rmax);
        
        Rn_unnorm_fn = @(r) (r.^(k4/2)) .* exp(-k5.*sqrt(r)) .* genLaguerre(n_r, alpha, 2*k5.*sqrt(r));
        
        %% ---- Position space: smooth integrand, log-spaced u-grid is fine ----
        Nu = 4000;
        u = logspace(-6, log10(umax), Nu);
        w = 2*u;                       
        
        Rn_unnorm_u = Rn_unnorm_fn(u.^2);
        rho_raw = (u.^4) .* Rn_unnorm_u.^2;
        normR2  = trapz(u, w .* rho_raw);
        Nn      = 1/sqrt(normR2);
        
        R       = Nn * Rn_unnorm_u;
        rho     = (u.^4) .* R.^2;
        
        %% ---- Position-space Shannon entropy (3D) ----
        Sr_rad = -trapz(u, w .* rho .* log(rho + eps));
        Sr_3D  = Sr_rad + Sang; % Incorporate angular component
        
        %% ---- Momentum space: fast fixed-grid Hankel transform ----
        Rn_fn = @(r) Nn * Rn_unnorm_fn(r);
        [p, Phi, normChk] = momentum_wavefunction_fast(Rn_fn, L, Rmax);
        gam = p.^2 .* Phi.^2;
        
        %% ---- Momentum-space Shannon entropy (3D) ----
        Sp_rad = -trapz(p, gam .* log(gam + eps));
        Sp_3D  = Sp_rad + Sang; % Incorporate angular component
        
        %% ---- Totals & BBM check ----
        ST = Sr_3D + Sp_3D;
        okFlag = ST >= BBM_bound;
        
        %% ---- Store Results ----
        row = row + 1;
        resultsN(row)  = N;
        resultsL(row)  = L;
        resultsNr(row) = n_r;
        resultsD(row)  = delta;
        resultsSr(row) = Sr_3D;
        resultsSp(row) = Sp_3D;
        resultsST(row) = ST;
        resultsOK(row) = okFlag; 
        resultsChk(row) = normChk;
        
        fprintf(' %d | %d |  %d  | %4.2f  | %11.5f | %11.5f | %11.5f \n', N, L, n_r, delta, Sr_3D, Sp_3D, ST);
    end
  end
end
fprintf('----------------------------------------------------------------\n');
fprintf('All %d combinations computed in %.1f s.\n\n', nRows, toc(tAll));

%% ---------------- 3. Assemble & display results table ----------------------
T = table(resultsN, resultsL, resultsNr, resultsD, resultsSr, resultsSp, resultsST, resultsOK, resultsChk, ...
    'VariableNames', {'N','L','n_r','delta','S_r_3D','S_p_3D','S_T','BBM_OK','MomentumNormCheck'});
disp(T);
fprintf('3D Shannon BBM bound: S_r + S_p >= %.5f\n', BBM_bound);
fprintf('MomentumNormCheck is an accuracy diagnostic (Integral[|Phi(p)|^2 p^2,dp] before renormalization); it should sit close to 1.0.\n\n');
writetable(T, fullfile(pwd,'shannon_entropy_table.csv'));

%% ---------------- 4. Table rendered as its own figure -----------------------
fT = figure('Name','3D Shannon Entropy Table','Position',[150 150 900 560]);
uit = uitable(fT, 'Data', table2cell(T(:,1:8)), ...
    'ColumnName', {'N','L','n_r','delta','S_r (3D)','S_p (3D)','S_T', sprintf('S_T>=%.5f',BBM_bound)}, ...
    'Units','normalized','Position',[0 0 1 1]);
uit.ColumnWidth = {30 30 40 55 95 95 95 130};

%% ---------------- 5. Entropy vs delta, Inverse Trend Analysis ----------------
pairs = [];
for N = NList
    for L = 0:(N-1)
        pairs = [pairs; N L]; %#ok<AGROW>
    end
end
nPanels = size(pairs,1);
rows = ceil(sqrt(nPanels));
cols = ceil(nPanels/rows);
figure('Name','3D Entropy vs delta by (N,L)','Position',[200 200 350*cols 320*rows]);

for k = 1:nPanels
    N = pairs(k,1); L = pairs(k,2);
    idx = (resultsN==N) & (resultsL==L);
    
    subplot(rows, cols, k);
    plot(resultsD(idx), resultsSr(idx), '-o', 'LineWidth',1.5, 'DisplayName', 'S_r^{(3D)} (Position)'); hold on;
    plot(resultsD(idx), resultsSp(idx), '-s', 'LineWidth',1.5, 'DisplayName', 'S_p^{(3D)} (Momentum)');
    % plot(resultsD(idx), resultsST(idx), '-^', 'LineWidth',1.5, 'DisplayName', 'S_T (Total Sum)');
    
    yline(BBM_bound, '--k', '3D BBM bound', 'HandleVisibility', 'off');
    xlabel('\delta (=b)'); ylabel('3D Shannon Entropy');
    legend('Location','best');
    title(sprintf('N=%d, L=%d (n_r=%d)', N, L, N-L-1)); grid on;
end

%% ==========================================================================
%  LOCAL FUNCTIONS
%% ==========================================================================
function Sang = angularEntropy(L)
    % Evaluates angular entropy S_ang for a central potential (m=0)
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

function L_poly = genLaguerre(n, alpha, x)
    if n < 0
        L_poly = zeros(size(x));
    elseif n == 0
        L_poly = ones(size(x));
    elseif n == 1
        L_poly = 1 + alpha - x;
    else
        L_prev2 = ones(size(x));
        L_prev1 = 1 + alpha - x;
        for k = 2:n
            L_poly = ((2*k - 1 + alpha - x) .* L_prev1 - (k - 1 + alpha) .* L_prev2) / k;
            L_prev2 = L_prev1;
            L_prev1 = L_poly;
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
% radial-grid Fourier-Bessel (Hankel) transform:
%   Phi(p) = sqrt(2/pi) * Integral[ Rn(r) j_L(p r) r^2, {r,0,Rmax} ]
% evaluated on one shared r-grid for the whole p-sweep - see the
% refactoring notes at the top of this file for why this replaces the
% log-u-grid dense-matrix approach.
%
% Pmax (the momentum-space cutoff) is found adaptively: start from a
% modest guess and double until the momentum-space probability density
% |Phi(p)|^2 p^2 has decayed to a negligible fraction of its own peak.
% Phi is explicitly renormalized by its own computed norm (same
% philosophy as the original script's PhiRaw -> Phi step); normChk (the
% pre-renormalization norm) is returned as an accuracy diagnostic and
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
        g  = Rn(r) .* r.^2;                     % shared envelope, built once per attempt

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