%% ==========================================================================
%  LMC Complexity & 3D BBM Compliant Analysis
%  System: Inverse-Square-Root plus Coulomb Potential (Formula Method)
%  Optimized with High-Resolution Log-Grids, Angular Entropy, & Preallocation
%% ==========================================================================
clear; clc; close all;

%% ---------------- 0. Natural units & fixed physical inputs -----------------
mu   = 1.0;     
hbar = 1.0;     
a    = 0.1;     % Coulomb parameter (Safe bound to avoid L=0 singularity)
Dim  = 3;       
BBM_bound = Dim * (1 + log(pi)); % ~6.43419

%% ---------------- 1. Scan Grid & Preallocation ------------------
b_vec = 0.1:0.1:1.0;        
NList = [1 2];              

Nu = 3500;
Np = 2500;

nCombos = sum(NList);            
nRows   = nCombos * length(b_vec);

resultsN     = zeros(nRows,1);
resultsL     = zeros(nRows,1);
resultsNr    = zeros(nRows,1);
resultsB     = zeros(nRows,1);
resultsSr    = zeros(nRows,1);
resultsDr    = zeros(nRows,1);
resultsCr    = zeros(nRows,1);
resultsCrExp = zeros(nRows,1);
resultsSp    = zeros(nRows,1);
resultsDp    = zeros(nRows,1);
resultsCp    = zeros(nRows,1);
resultsCpExp = zeros(nRows,1);
resultsST    = zeros(nRows,1);
resultsOK    = false(nRows,1);

row = 0;

fprintf('Starting 3D BBM Compliant LMC Calculations...\n');
fprintf('------------------------------------------------------------\n');
fprintf(' N | L | n_r |  b   |    3D S_r + S_p   | BBM Pass? | C_r (Linear) \n');
fprintf('------------------------------------------------------------\n');

%% ---------------- 2. Main Physics Loop ------------------
for N_prin = NList
  for L = 0:(N_prin-1)
    n_r = N_prin - L - 1;

    % L-dependent loop invariants & Angular Entropy
    disc = (2*L + 1)^2 - (8 * mu * a / hbar^2);
    if disc < 0
        error('Unphysical parameters: (2L+1)^2 - 8*mu*a/hbar^2 < 0');
    end
    D_param = n_r + 0.5 + sqrt(disc);
    k4      = -1 + sqrt(disc);
    alpha   = 2 * k4 + 2;
    Sang    = angularEntropy(L); % 3D spherical harmonic angular contribution

    for i_b = 1:length(b_vec)
        b = b_vec(i_b);

        k5 = (4 * mu * b) / (hbar^2 * D_param);

        %% ---- Adaptive High-Res Logarithmic Grids ----
        u_max = min(max(40, 60 / k5), 100);
        u = logspace(-6, log10(u_max), Nu); 
        w = 2*u;

        % Adaptive momentum bound governed by inverse spatial proportionality
        pmax_adaptive = max(15.0, 200 / (u_max^2));
        p = logspace(-7, log10(pmax_adaptive), Np); 

        %% ---- Position Space Wavefunction & Density ----
        Lnu = LaguerreGen(n_r, alpha, 2 * k5 .* u);
        Rn_unnorm = (u.^k4) .* exp(-k5 .* u) .* Lnu;

        rho_raw = (u.^4) .* Rn_unnorm.^2;
        normR2  = trapz(u, w .* rho_raw);
        Rn      = (1/sqrt(normR2)) * Rn_unnorm;

        rho = (u.^4) .* Rn.^2;

        %% ---- Position LMC & 3D Entropy Components ----
        Sr_rad = -trapz(u, w .* rho .* log(rho + eps));
        Sr_3D  = Sr_rad + Sang; % Full 3D position Shannon entropy
        
        Dr = trapz(u, w .* (rho.^2));
        Cr = Sr_3D * Dr;
        Cr_exp = exp(Sr_3D) * Dr;

        %% ---- Momentum Space Wavefunction & Density ----
        J = sphBessel(p(:) * (u.^2), L);      
        integrand = 2*(u.^5) .* Rn;
        PhiRaw = sqrt(2/pi) * trapz(u, J .* integrand, 2)';   

        normP2 = trapz(p, p.^2 .* PhiRaw.^2);
        Phi = (1/sqrt(normP2)) * PhiRaw;

        gam = p.^2 .* Phi.^2;

        %% ---- Momentum LMC & 3D Entropy Components ----
        Sp_rad = -trapz(p, gam .* log(gam + eps));
        Sp_3D  = Sp_rad + Sang; % Full 3D momentum Shannon entropy
        
        Dp = trapz(p, gam.^2);
        Cp = Sp_3D * Dp;
        Cp_exp = exp(Sp_3D) * Dp;

        %% ---- BBM Bound Check on Total 3D Entropy Sum ----
        ST = Sr_3D + Sp_3D;
        okFlag = ST >= BBM_bound;

        %% ---- Store Results ----
        row = row + 1;
        resultsN(row)     = N_prin;
        resultsL(row)     = L;
        resultsNr(row)    = n_r;
        resultsB(row)     = b;
        resultsSr(row)    = Sr_3D;
        resultsDr(row)    = Dr;
        resultsCr(row)    = Cr;
        resultsCrExp(row) = Cr_exp;
        resultsSp(row)    = Sp_3D;
        resultsDp(row)    = Dp;
        resultsCp(row)    = Cp;
        resultsCpExp(row) = Cp_exp;
        resultsST(row)    = ST;
        resultsOK(row)    = okFlag;

        fprintf(' %d | %d |  %d  | %4.1f |    %9.4f    |    %d    | %14.6f \n', ...
            N_prin, L, n_r, b, ST, okFlag, Cr);
    end
  end
end
fprintf('------------------------------------------------------------\n');

%% ---------------- 3. Assemble & Display Table ----------------------
T = table(resultsN, resultsL, resultsNr, resultsB, ...
    resultsSr, resultsSp, resultsST, resultsOK, ...
    resultsDr, resultsDp, resultsCr, resultsCrExp, ...
    'VariableNames', {'N','L','n_r','b', ...
    'S_r_3D','S_p_3D','S_T','BBM_OK','D_r','D_p','C_r_Linear','C_r_Exp'});
disp(T);
writetable(T, fullfile(pwd,'LMC_3D_BBM_table.csv'));

%% ---------------- 4. Table Rendered as UI Figure --------------------------
fT = figure('Name','LMC & 3D BBM Compliance Table','Position',[100 100 1150 400]);
uit = uitable(fT, 'Data', table2cell(T), ...
    'ColumnName', {'N','L','n_r','b','S_r (3D)','S_p (3D)','S_T (Sr+Sp)','BBM Pass?','D_r','D_p','C_r (S*D)','C_r (e^S*D)'}, ...
    'Units','normalized','Position',[0 0 1 1]);
uit.ColumnWidth = {30, 30, 35, 40, 75, 75, 95, 75, 75, 75, 85, 95};

%% ---------------- 5. Trend Analysis & Verification Plots ------------------
pairs = [];
for N_prin = NList
    for L = 0:(N_prin-1)
        pairs = [pairs; N_prin L]; %#ok<AGROW>
    end
end
nPanels = size(pairs,1);

for k = 1:nPanels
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

    subplot(2,3,2);
    plot(bb, resultsDr(idx), '-o', 'LineWidth',1.5, 'DisplayName','D_r'); hold on;
    plot(bb, resultsDp(idx), '-s', 'LineWidth',1.5, 'DisplayName','D_p');
    xlabel('b'); ylabel('Disequilibrium'); legend('Location','best');
    title('Disequilibria'); grid on;

    subplot(2,3,3);
    plot(bb, resultsCr(idx), '-o', 'LineWidth',1.5, 'DisplayName','C_r = S_r D_r'); hold on;
    plot(bb, resultsCp(idx), '-s', 'LineWidth',1.5, 'DisplayName','C_p = S_p D_p');
    xlabel('b'); ylabel('LMC complexity (linear)'); legend('Location','best');
    title('Linear LMC Complexity'); grid on;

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