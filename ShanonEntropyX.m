% --- Defining grid ---
x  = linspace(-10, 10, 10000);
dx = x(2) - x(1);

% --- Defining wave function (ground state harmonic oscillator) ---
psi = 

% --- Probability density ---
rho = abs(psi).^2;

% Normalization check
norm_check = trapz(x, rho);
fprintf('Normalization: %.6f\n', norm_check);

% --- For Shannon Entropy ---
integrand           = zeros(size(rho));
nonzero             = rho > 1e-300;
integrand(nonzero)  = rho(nonzero) .* log(rho(nonzero));

Sx = -trapz(x, integrand);
fprintf('Shannon Entropy Sx = %.6f\n', Sx);
fprintf('Analytical answer  = %.6f\n', 1 + log(sqrt(pi)));

% --- The Plots ---
figure;

subplot(2,1,1);
plot(x, rho, 'b', 'LineWidth', 2);
xlabel('x');
ylabel('rho(x)');
title(sprintf('Probability Density  —  norm = %.4f', norm_check));
grid on;

subplot(2,1,2);
plot(x, -integrand, 'r', 'LineWidth', 2);
xlabel('x');
ylabel('-rho * ln(rho)');
title(sprintf('Entropy Integrand  —  Sx = %.4f', Sx));
grid on;