%% MAIN SCRIPT
function calculate_entropy()
    % --- 1. SET YOUR PHYSICAL PARAMETERS HERE ---
    n    = 0;       % Principal quantum number (0, 1, 2...)
    k4   = 0.5;     % Constant from the Formula Method
    E    = -1.0;    % Energy (MUST be negative for bound states)
    mu   = 1.0;     % Reduced mass
    hbar = 1.0;     % Reduced Planck constant
    
    fprintf('Calculating for n=%d, k4=%.2f, E=%.2f...\n', n, k4, E);

    % --- 2. DERIVED CONSTANTS ---
    k5 = sqrt(-8 * mu * E / hbar^2);
    alpha = 2 * k4 + 2;

    % --- 3. CALCULATE NORMALIZATION CONSTANT (Nn) ---
    % Using the I3 integral logic provided in your derivation
    I3 = calculate_I3(n, alpha);
    
    % Derived formula for Nn:
    % Nn = (2k5)^((alpha+4)/2) * sqrt( [Gamma(n+alpha+1)^2] / [2 * (n!)^2 * Gamma(alpha+1)^2 * I3] )
    term_num = gamma(n + alpha + 1)^2;
    term_den = 2 * factorial(n)^2 * gamma(alpha + 1)^2 * I3;
    Nn = (2 * k5)^((alpha + 4) / 2) * sqrt(term_num / term_den);

    % --- 4. DEFINE POSITION-SPACE WAVE FUNCTION R(r) ---
    % R_n(r) = Nn * r^(k4/2) * exp(-k5*sqrt(r)) * L_n^alpha(2*k5*sqrt(r))
    Rn = @(r) Nn .* (r.^(k4/2)) .* exp(-k5 .* sqrt(r)) .* ...
              LaguerreGen(n, alpha, 2 * k5 .* sqrt(r));

    % --- 5. COMPUTE MOMENTUM-SPACE WAVE FUNCTION phi(p) ---
    % We use the Fourier-Bessel (Hankel) transform for l=0:
    % phi(p) = sqrt(2/pi) * integral_0^inf [ R(r) * sin(pr)/(pr) * r^2 ] dr
    
    p_grid = linspace(0.01, 10, 300); % Momentum grid
    phi_p = zeros(size(p_grid));
    
    fprintf('Performing Fourier-Bessel Transform...\n');
    for i = 1:length(p_grid)
        p = p_grid(i);
        % Integrand: R(r) * j0(pr) * r^2
        % Note: sin(pr)/(pr) is the spherical Bessel j0
        integrand_phi = @(r) sqrt(2/pi) .* Rn(r) .* (sin(p*r)./(p*r)) .* r.^2;
        
        % Numerical integration over r
        phi_p(i) = integral(integrand_phi, 0, Inf, 'RelTol', 1e-8, 'AbsTol', 1e-10);
    end

    % --- 6. CALCULATE SHANNON MOMENTUM ENTROPY (Sp) ---
    % Density in momentum space: rho(p) = |phi(p)|^2 / (4*pi)
    rho_p = (abs(phi_p).^2) ./ (4 * pi);
    
    % Entropy integrand: - rho(p) * ln(rho(p)) * 4*pi*p^2
    % (The 4*pi's cancel out inside the log if we use the 3D volume element)
    % Sp = - integral [ |phi(p)|^2 * ln(|phi(p)|^2 / 4pi) * p^2 ] dp
    ent_integrand = - (abs(phi_p).^2) .* log(rho_p) .* p_grid.^2;
    
    Sp = trapz(p_grid, ent_integrand);

    % --- 7. DISPLAY RESULTS AND PLOT ---
    fprintf('--------------------------------------\n');
    fprintf('Normalization Constant (Nn): %e\n', Nn);
    fprintf('Momentum Shannon Entropy (Sp): %.6f\n', Sp);
    fprintf('--------------------------------------\n');

    subplot(2,1,1);
    r_plot = linspace(0.01, 20, 500);
    plot(r_plot, Rn(r_plot).^2, 'LineWidth', 1.5);
    title('Position Space Density $|R_n(r)|^2 r^2$'); grid on;
    
    subplot(2,1,2);
    plot(p_grid, abs(phi_p).^2, 'r', 'LineWidth', 1.5);
    title('Momentum Space Density $|\phi_n(p)|^2$'); grid on;
end

%% HELPER FUNCTIONS

function I3 = calculate_I3(n, alpha)
    % Implements the derived moment integral from your prompt
    % Drop any binomial where the lower index is negative
    
    term1 = nchoosek_safe(alpha + n + 3, n);
    term2 = 9 * nchoosek_safe(alpha + n + 2, n - 1);
    term3 = 9 * nchoosek_safe(alpha + n + 1, n - 2);
    term4 = nchoosek_safe(alpha + n, n - 3);
    
    I3 = gamma(alpha + 4) * (term1 + term2 + term3 + term4);
end

function val = nchoosek_safe(n, k)
    if k < 0 || k > n
        val = 0;
    else
        % Use gamma-based definition to handle non-integer n (from alpha)
        val = exp(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1));
    end
end

function L = LaguerreGen(n, alpha, x)
    % Recursion formula for Generalized Laguerre Polynomials
    % Robust for non-integer alpha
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