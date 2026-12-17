%% ==========================================================================
%  Energy Eigenvalue Table for the Inverse-Square-Root plus Coulomb
%  Potential, V(r) = -a/r - b/sqrt(r), solved via the Formula Method.
%
%     E_{N,L} = -2*mu*b^2 / ( hbar^2 * [ n_r + 1/2 + sqrt((2L+1)^2 - 8*mu*a/hbar^2) ]^2 )
%
%  Quantum numbers follow the hydrogenic convention (same as the entropy
%  script):
%     N   = principal quantum number   (N = 1, 2, 3, ...)
%     L   = orbital angular momentum,   0 <= L <= N-1
%     n_r = N - L - 1                  (radial quantum number appearing
%                                        directly in the formula above)
%
%  a = Coulomb potential parameter (fixed)
%  b = inverse-square-root potential parameter (scanned, "delta")
%% ==========================================================================

clear; clc; close all;

%% ---------------- 0. Physical inputs ----------------------------------
mu   = 1;      % reduced mass   (natural units: hbar = mu = 1)
hbar = 1;
a0   = 0.02;   % Coulomb potential parameter 'a' (FIXED); must satisfy
               % (2L+1)^2 > 8*mu*a0/hbar^2 for every L used below.

%% ---------------- 1. Scan grid: N (principal), L, and delta(=b) --------
deltaList = 0.1:0.1:1.0;     % this is 'b', the inverse-square-root strength
NList     = [1 2];              % principal quantum number: ground, 1st excited

resultsN  = [];  resultsL  = [];  resultsNr = [];
resultsD  = [];  resultsE  = [];

%% ---------------- 2. Main loop ------------------------------------------
for N = NList
  for L = 0:(N-1)              % hydrogenic constraint: 0 <= L <= N-1
    n_r = N - L - 1;            % radial quantum number

    for delta = deltaList       % delta == b
        E = energyFormula(n_r, L, delta, a0, mu, hbar);

        resultsN(end+1)  = N;   %#ok<*SAGROW>
        resultsL(end+1)  = L;
        resultsNr(end+1) = n_r;
        resultsD(end+1)  = delta;
        resultsE(end+1)  = E;
    end
  end
end

%% ---------------- 3. Assemble & display results table -------------------
T = table(resultsN', resultsL', resultsNr', resultsD', resultsE', ...
    'VariableNames', {'N','L','n_r','delta','E_n'});
disp(T);

writetable(T, fullfile(pwd,'energy_table.csv'));

%% ---------------- 4. Table rendered as its own figure --------------------
fT = figure('Name','Energy Eigenvalue Table','Position',[150 150 560 460]);
uit = uitable(fT, 'Data', table2cell(T), ...
    'ColumnName', {'N','L','n_r','delta','E_n'}, ...
    'Units','normalized','Position',[0 0 1 1]);
uit.ColumnWidth = {30 30 40 55 100};

%% ---------------- 5. E_n vs delta, all states overlaid -------------------
pairs = [];
for N = NList
    for L = 0:(N-1)
        pairs = [pairs; N L]; %#ok<AGROW>
    end
end
nStates = size(pairs,1);

figure('Name','E_n vs delta','Position',[200 200 700 500]);
markers = {'-o','-s','-^','-d','-v','-p'};
hold on;
for k = 1:nStates
    N = pairs(k,1); L = pairs(k,2);
    idx = (resultsN==N) & (resultsL==L);
    plot(resultsD(idx), resultsE(idx), markers{mod(k-1,numel(markers))+1}, ...
        'LineWidth',1.6, 'MarkerSize',6, ...
        'DisplayName', sprintf('N=%d, L=%d (n_r=%d)', N, L, N-L-1));
end
hold off;
xlabel('\delta (=b)'); ylabel('E_{N,L}');
title('Energy eigenvalues vs \delta'); legend('Location','best'); grid on;

%% ---------------- 6. Energy-level diagram at a chosen delta --------------
% %% ---------------- 6. Optimized Energy-Level Diagram (FIXED) --------------
% delta_ref = 0.05;   % Choose representative delta
% if ~ismember(delta_ref, deltaList)
%     delta_ref = deltaList(round(numel(deltaList)/2));  
% end
% 
% figure('Name',sprintf('Energy-level diagram (\\delta=%.2f)',delta_ref), ...
%        'Position',[250 250 600 500]);
% hold on;
% 
% % Define colors to distinguish principal shells (N=1, N=2, etc.)
% shellColors = lines(numel(NList)); 
% 
% for k = 1:nStates
%     N = pairs(k,1); L = pairs(k,2); n_r = N-L-1;
%     E = energyFormula(n_r, L, delta_ref, a0, mu, hbar);
% 
%     % Find which N shell this belongs to for coloring
%     nIdx = find(NList == N);
% 
%     % 1. DRAW HORIZONTAL BARS: Standard width 0.6 centered at L
%     line([L-0.3, L+0.3], [E E], 'Color', shellColors(nIdx,:), 'LineWidth', 3);
% 
%     % 2. ADD LABELS: Positioned slightly to the right of the bar
%     text(L+0.35, E, sprintf(' N=%d, L=%d', N, L), ...
%         'FontSize', 10, 'FontWeight', 'bold', 'Color', shellColors(nIdx,:), ...
%         'VerticalAlignment', 'middle');
% end
% 
% % --- FORMATTING FOR A "PHYSICS" DIAGRAM ---
% xlabel('Orbital Angular Momentum (L)', 'FontSize', 12); 
% ylabel('Energy E_{N,L}', 'FontSize', 12);
% title(sprintf('Discrete Energy Levels for \\delta = %.2f', delta_ref), 'FontSize', 14);
% 
% % FIXED SCALING: Tighten the x-axis to only the L values present
% maxL = max(pairs(:,2));
% xlim([-0.6, maxL + 0.8]); % Limits the empty space and leaves room for labels
% xticks(0:maxL);           % FORCES ticks to be integer L values (0, 1, ...)
% grid on;
% set(gca, 'GridAlpha', 0.1); % Makes grid lines subtle to focus on the levels
% 
% hold off;

%% ==========================================================================
%  LOCAL FUNCTION
%% ==========================================================================

function E = energyFormula(n_r, L, delta, a, mu, hbar)
    % n_r = N - L - 1 (radial quantum number), delta == b, a = Coulomb param
    disc = (2*L+1)^2 - 8*mu*a/hbar^2;
    if disc < 0
        error('Unphysical parameters: (2L+1)^2 - 8*mu*a/hbar^2 < 0 for L=%d, a=%.4f', L, a);
    end
    D = n_r + 0.5 + sqrt(disc);
    E = -2*mu*delta^2/(hbar^2 * D^2);
end