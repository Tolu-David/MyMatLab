%% ==========================================================================
%  Fisher Information (Position + Momentum) and Fisher-Stam Inequality Analysis
%  System: Inverse-Square-Root plus Coulomb Potential, solved via Formula Method.
%
%  Verifies the Fisher-Stam uncertainty relation:
%           I_r^(3D) * I_p^(3D)  >=  36      [Fisher-Stam bound]
%% ==========================================================================
clear; clc; close all;

warning('off', 'MATLAB:quadgk:MaxIntervalCountReached');
warning('off', 'MATLAB:quadgk:MinStepSizeReached');
warning('off', 'MATLAB:integral:MaxIntervalCountReached');

%% ---------------- 0. Natural units & fixed physical inputs -----------------
mu   = 1.0;     % Reduced mass
hbar = 1.0;     % Reduced Planck's constant
a    = 0.1;     % Coulomb potential parameter 'a'

%% ---------------- 1. Scan grid: NList, L = 0:(N-1), and b ------------------
b_vec    = 0.1:0.1:1.0;     % Inverse-square-root strength parameter 'b'
NList    = [1 2];           % Principal quantum number: ground, 1st excited
FS_bound = 36.0;            % Fisher-Stam lower bound

resultsN  = [];  resultsL  = [];  resultsNr = [];  resultsB  = [];  resultsE  = [];
resultsIr = [];  resultsIp = [];  resultsFS = [];  resultsOK = false(1,0);

%% ---------------- 2. Main loop over N, L, and parameter b ------------------
for N = NList
  for L = 0:(N-1)
    n_r = N - L - 1;        % radial (Laguerre) quantum number
    
    figR = figure('Name',sprintf('N=%d, L=%d (n_r=%d) : Densities and Fisher Information', N, L, n_r), ...
                   'Position',[80 80 1100 650]);
    plotIdx = 1;
    
    for i_b = 1:length(b_vec)
        b = b_vec(i_b);
        
        %% ---- Exact closed-form physics (uses n_r) ----
        disc = (2*L + 1)^2 - (8 * mu * a / hbar^2);
        if disc < 0
            error('Unphysical parameters: (2L+1)^2 - 8*mu*a/hbar^2 < 0 for L=%d, a=%.4f', L, a);
        end
        
        D     = n_r + 0.5 + sqrt(disc);
        E     = -(2 * mu * b^2) / (hbar^2 * D^2);
        k4    = -1 + sqrt(disc);
        k5    = (4 * mu * b) / (hbar^2 * D);
        gamma = 2 * k4 + 2;
        
        %% ---- Optimized spatial upper bound & wavefunction ----
        u_max = min(max(25, 35 / k5), 55);
        
        Rn_unnorm = @(r) (r.^(k4/2)) .* exp(-k5 .* sqrt(r)) .* LaguerreGen(n_r, gamma, 2 * k5 .* sqrt(r));
        
        norm_integrand = @(u) 2 .* abs(Rn_unnorm(u.^2)).^2 .* (u.^5);
        N_n = 1 / sqrt(integral(norm_integrand, 1e-10, u_max, 'RelTol', 1e-8, 'AbsTol', 1e-10));
        Rn = @(r) N_n .* Rn_unnorm(r);
        
        %% ---- Position-space Fisher Information (I_r) ----
        dRndr_unnorm = @(r) ...
            (k4/2) .* max(r, realmin).^(k4/2 - 1) .* exp(-k5 .* sqrt(max(r, realmin))) .* LaguerreGen(n_r, gamma, 2 * k5 .* sqrt(max(r, realmin))) ...
          - (k5/2) .* max(r, realmin).^(k4/2 - 0.5) .* exp(-k5 .* sqrt(max(r, realmin))) .* LaguerreGen(n_r, gamma, 2 * k5 .* sqrt(max(r, realmin))) ...
          - k5 .* max(r, realmin).^(k4/2 - 0.5) .* exp(-k5 .* sqrt(max(r, realmin))) .* LaguerreGen(n_r - 1, gamma + 1, 2 * k5 .* sqrt(max(r, realmin)));
        
        dRndr = @(r) N_n .* dRndr_unnorm(r);
        
        Ir_integrand = @(u) 2 .* ( (dRndr(u.^2)).^2 + (L * (L + 1) ./ max(u.^4, realmin)) .* (Rn(u.^2)).^2 ) .* (u.^5);
        I_r = integral(Ir_integrand, 1e-10, u_max, 'RelTol', 1e-7, 'AbsTol', 1e-10);
        
        %% ---- Momentum-space Fisher Information (I_p) via High-Res Log Grid ----
        p_vec = logspace(-6, 1.6, 1200); 
        
        dphi_dp_scalar = @(p) sqrt(2/pi) * quadgk( ...
            @(u) 2 .* Rn(u.^2) .* deriv_sph_bessel(L, p .* (u.^2)) .* (u.^7), ...
            1e-10, u_max, ...
            'RelTol', 1e-4, ...
            'AbsTol', 1e-7, ...
            'MaxIntervalCount', 50000);
        
        dphi_dp_vec = arrayfun(dphi_dp_scalar, p_vec);
        Ip_integrand_vals = (dphi_dp_vec).^2 .* (p_vec.^2);
        I_p = trapz(p_vec, Ip_integrand_vals);
        
        %% ---- 3D scaling & Fisher-Stam inequality verification ----
        I_r_3D = 4 * I_r;
        I_p_3D = 4 * I_p;
        FS_product = I_r_3D * I_p_3D;
        okFlag = FS_product >= FS_bound;
        
        resultsN(end+1)  = N;      %#ok<*SAGROW>
        resultsL(end+1)  = L;
        resultsNr(end+1) = n_r;
        resultsB(end+1)  = b;
        resultsE(end+1)  = E;
        resultsIr(end+1) = I_r_3D;
        resultsIp(end+1) = I_p_3D;
        resultsFS(end+1) = FS_product;
        resultsOK(end+1) = okFlag;
        
        %% ---- Visualization for b = 0.5 snapshot subset ----
        if abs(b - 0.5) < 1e-4
            r_plot = linspace(1e-4, (u_max)^2 / 3, 1000);
            prob_density_r = abs(Rn(r_plot)).^2 .* r_plot.^2;
            Ir_density_plot = ( (dRndr(r_plot)).^2 + (L * (L + 1) ./ max(r_plot.^2, realmin)) .* (Rn(r_plot)).^2 ) .* r_plot.^2;
            
            phi_scalar = @(p) sqrt(2/pi) * quadgk( ...
                @(u) 2 .* Rn(u.^2) .* sph_bessel(L, p .* (u.^2)) .* (u.^5), ...
                1e-10, u_max, 'RelTol', 1e-4, 'AbsTol', 1e-7, 'MaxIntervalCount', 50000);
            phi_vec = arrayfun(phi_scalar, p_vec);
            prob_density_p = abs(phi_vec).^2 .* p_vec.^2;
            
            figure(figR);
            
            % 1. Radial Probability Density
            subplot(1,3,1);
            plot(r_plot, prob_density_r, 'b-', 'LineWidth', 1.5);
            xlabel('r'); ylabel('|R(r)|^2 r^2');
            title(sprintf('Radial Density (b=%.1f)', b)); grid on;
            
            % 2. Momentum Probability Density
            subplot(1,3,2);
            semilogx(p_vec, prob_density_p, 'r-', 'LineWidth', 1.5);
            xlabel('p (log scale)'); ylabel('|\phi(p)|^2 p^2');
            title(sprintf('Momentum Density (b=%.1f)', b)); grid on;
            
            % 3. Fisher Information Density
            subplot(1,3,3);
            plot(r_plot, Ir_density_plot, 'k-', 'LineWidth', 1.5);
            xlabel('r'); ylabel('I_r density');
            title(sprintf('Fisher Density (b=%.1f)', b)); grid on;
            
            drawnow;
        end
    end
  end
end

warning('on', 'MATLAB:quadgk:MaxIntervalCountReached');
warning('on', 'MATLAB:quadgk:MinStepSizeReached');
warning('on', 'MATLAB:integral:MaxIntervalCountReached');

%% ---------------- 3. Assemble & display results table ----------------------
T = table(resultsN', resultsL', resultsNr', resultsB', resultsE', resultsIr', resultsIp', resultsFS', resultsOK', ...
    'VariableNames', {'N','L','n_r','b','E_n','I_r_3D','I_p_3D','FS_Product','FS_OK'});
disp(T);
fprintf('Fisher-Stam bound: I_r^(3D) * I_p^(3D) >= %.1f\n', FS_bound);
writetable(T, fullfile(pwd,'fisher_information_table.csv'));

%% ---------------- 4. Table rendered as its own figure -----------------------
fT = figure('Name','Fisher Information Table','Position',[150 150 820 560]);
uit = uitable(fT, 'Data', table2cell(T), ...
    'ColumnName', {'N','L','n_r','b','E_n','I_r (3D)','I_p (3D)','Product', sprintf('Product>=%.1f',FS_bound)}, ...
    'Units','normalized','Position',[0 0 1 1]);
uit.ColumnWidth = {30, 30, 35, 45, 85, 85, 85, 85, 110};

%% ---------------- 5. Fisher Information vs b, one panel per (N,L) -----------
pairs = [];
for N = NList
    for L = 0:(N-1)
        pairs = [pairs; N L]; %#ok<AGROW>
    end
end
nPanels = size(pairs,1);
rows = ceil(sqrt(nPanels));
cols = ceil(nPanels/rows);
figure('Name','Fisher Information & Product vs b by (N,L)','Position',[200 200 350*cols 320*rows]);

for k = 1:nPanels
    N = pairs(k,1); L = pairs(k,2);
    idx = (resultsN==N) & (resultsL==L);
    
    subplot(rows, cols, k);
    plot(resultsB(idx), resultsIr(idx), '-o', 'LineWidth',1.5); hold on;
    plot(resultsB(idx), resultsIp(idx), '-s', 'LineWidth',1.5);
    plot(resultsB(idx), resultsFS(idx), '-^', 'LineWidth',1.5);
    
    yline(FS_bound, '--k', 'FS Bound (36)');
    xlabel('Parameter b'); ylabel('Fisher Measures');
    legend('I_r^{(3D)}','I_p^{(3D)}','Product','Location','best');
    title(sprintf('N=%d, L=%d (n_r=%d)', N, L, N-L-1)); grid on;
end

%% ==========================================================================
%  LOCAL FUNCTIONS
%% ==========================================================================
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

function jL = sph_bessel(L, z)
    z = z + realmin; 
    jL = sqrt(pi ./ (2 .* z)) .* besselj(L + 0.5, z);
end

function djL = deriv_sph_bessel(L, z)
    z = z + realmin; 
    if L == 0
        djL = -sph_bessel(1, z);
    else
        djL = (L ./ z) .* sph_bessel(L, z) - sph_bessel(L + 1, z);
    end
end