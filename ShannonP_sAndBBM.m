function full_quantum_entropy_analysis()
    % =====================================================================
    % 1. PHYSICAL PARAMETERS
    % =====================================================================
    n    = 0;       % Principal quantum number
    k4   = 0.5;     % Potential parameter
    E    = -1.5;    % Energy (must be negative)
    mu   = 1.0;     % Reduced mass
    hbar = 1.0;     % Reduced Planck constant

    k5    = sqrt(-8 * mu * E / hbar^2);
    alpha = 2 * k4 + 2;

    % =====================================================================
    % 2. WAVE FUNCTION DEFINITION (R and F)
    % =====================================================================
    % F is the Generalized Laguerre Polynomial L_n^(alpha)
    % R_n(r) = Nn * r^(k4/2) * exp(-k5*sqrt(r)) * F
    
    % Unnormalized radial function
    Rn_raw = @(r) r.^(k4/2) .* exp(-k5 .* sqrt(r)) .* ...
                  LaguerreGen(n, alpha, 2 * k5 .* sqrt(r));

    % Numerical Normalization for Nn
    norm_integral = integral(@(r) Rn_raw(r).^2 .* r.^2, 0, Inf, 'RelTol', 1e-12);
    Nn = 1 / sqrt(norm_integral);
    
    % Normalized Radial Wave Function
    Rn = @(r) Nn .* Rn_raw(r);

    % =====================================================================
    % 3. POSITION-SPACE ENTROPY (Sr)
    % =====================================================================
    % 3D Density rho(r) = |Rn|^2 / 4pi
    rho_r_3d = @(r) (Rn(r).^2) ./ (4 * pi);
    sr_integrand = @(r) - (Rn(r).^2) .* log(rho_r_3d(r) + realmin) .* r.^2;
    Sr = integral(sr_integrand, 0, Inf, 'RelTol', 1e-10);

    % =====================================================================
    % 4. MOMENTUM-SPACE ENTROPY (Sp)
    % =====================================================================
    % Fourier-Bessel Transform (Hankel Transform for l=0)
    p_grid = logspace(-3, 1.5, 400); 
    phi_p = zeros(size(p_grid));
    
    fprintf('Computing Momentum Transform (this may take a moment)...\n');
    for i = 1:length(p_grid)
        p = p_grid(i);
        % Kernel: sqrt(2/pi) * sin(pr)/(pr)
        target = @(r) sqrt(2/pi) .* Rn(r) .* (sin(p*r)./(p*r)) .* r.^2;
        phi_p(i) = integral(target, 0, Inf, 'RelTol', 1e-8);
    end

    rho_p_3d = (abs(phi_p).^2) ./ (4 * pi);
    sp_integrand = - (abs(phi_p).^2) .* log(rho_p_3d + realmin) .* p_grid.^2;
    Sp = trapz(p_grid, sp_integrand);

    % =====================================================================
    % 5. BBM INEQUALITY VERIFICATION
    % =====================================================================
    BBM_bound = 3 * (1 + log(pi));
    EntropySum = Sr + Sp;

    % =====================================================================
    % 6. GRAPHICAL OUTPUT
    % =====================================================================
    figure('Color', 'w', 'Name', 'Quantum Entropy Analysis');

    % Plot 1: Position Density (Top Left)
    subplot(2,2,1);
    r_vals = linspace(0.001, 15, 500);
    plot(r_vals, (Rn(r_vals).^2).*r_vals.^2, 'LineWidth', 2, 'Color', [0 0.45 0.74]);
    grid on; xlabel('r'); ylabel('|R_n(r)|^2 r^2');
    title('Position Space Density');

    % Plot 2: Momentum Density (Top Right)
    subplot(2,2,2);
    plot(p_grid, (abs(phi_p).^2).*p_grid.^2, 'LineWidth', 2, 'Color', [0.85 0.33 0.1]);
    grid on; xlabel('p'); ylabel('|\phi_n(p)|^2 p^2');
    title('Momentum Space Density');

    % Plot 3: Entropy Bar Chart (Bottom - Merged)
    subplot(2,2,[3,4]); % Merges bottom two slots into one wide plot
    hBar = bar([Sr, Sp, EntropySum], 'FaceColor', 'flat');
    hBar.CData(1,:) = [0.2 0.6 0.5];
    hBar.CData(2,:) = [0.9 0.6 0.1];
    hBar.CData(3,:) = [0.5 0.2 0.6];
    hold on;
    yline(BBM_bound, '--r', 'BBM Lower Bound', 'LineWidth', 2);
    set(gca, 'XTickLabel', {'S_r', 'S_p', 'S_r + S_p'});
    ylabel('Entropy (nats)');
    title(['BBM Verification (Sum = ', num2str(EntropySum, '%.4f'), ')']);
    grid on;

    % Display Results in Console
    fprintf('\n--- Entropy Results ---\n');
    fprintf('Position Entropy (Sr): %.4f\n', Sr);
    fprintf('Momentum Entropy (Sp): %.4f\n', Sp);
    fprintf('Total Entropy:         %.4f\n', EntropySum);
    fprintf('BBM Bound:             %.4f\n', BBM_bound);
    if EntropySum >= BBM_bound
        fprintf('Status: BBM Inequality Satisfied.\n');
    else
        fprintf('Status: BBM Inequality Failed (Check numerical convergence).\n');
    end
end

function L = LaguerreGen(n, alpha, x)
    % Stable Three-Term Recurrence for Generalized Laguerre Polynomials
    if n == 0
        L = ones(size(x));
        return;
    elseif n == 1
        L = 1 + alpha - x;
        return;
    end
    L_prev = ones(size(x));
    L_curr = 1 + alpha - x;
    for i = 1:n-1
        L_next = ((2*i + alpha + 1 - x) .* L_curr - (i + alpha) * L_prev) / (i + 1);
        L_prev = L_curr;
        L_curr = L_next;
    end
    L = L_curr;
end