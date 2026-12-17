%% ISRC_wavefunction_ShannonEntropy.m
%
% Radial wave function (Formula Method solution) for the
% Inverse-Square-Root + Coulomb potential:
%
%   R_n(r) = N_n * r^(k4/2) * exp(-k5*sqrt(r)) * 1F1(-n; 2*k4+3; 2*k5*sqrt(r))
%
% where s = sqrt(r),  k1 = 3,  k5 = sqrt(-8*mu*E/hbar^2)
%
% This script:
%   1) builds the (unnormalized) radial function using MATLAB's
%      built-in confluent hypergeometric function hypergeom(-n,b,z)
%      (it truncates automatically to the exact Laguerre polynomial
%      because -n is a non-positive integer -- no manual series needed)
%   2) normalizes it via  int_0^inf |R(r)|^2 r^2 dr = 1
%   3) computes the position-space (radial) Shannon entropy
%         S_r = - int_0^inf  rho(r) * ln(rho(r)) dr ,   rho(r)=r^2|R(r)|^2
%
% -------------------------------------------------------------------
% >>> EDIT THE INPUT BLOCK BELOW WITH YOUR OWN VALUES <<<
% -------------------------------------------------------------------

clear; clc;

%% ---------------- USER INPUTS ----------------
mu   = 1;          % reduced mass  (use your value / natural units)
hbar = 1;          % hbar          (use your value / natural units)
n    = 0;          % radial quantum number n = 0,1,2,...
k4   = 1.5;        % <-- from YOUR k4(l, potential parameters) formula
E    = -0.25;      % <-- energy eigenvalue E_{n} for this (n,k4) (must be E<0)

% ------------------------------------------------------------------

%% ---------------- DERIVED PARAMETERS ----------------
k1 = 3;                          % fixed by the s = sqrt(r) mapping
k5 = sqrt(-8*mu*E/hbar^2);       % must be real & positive for bound states
b  = 2*k4 + k1;                  % = 2*k4 + 3, second parameter of 1F1
alpha = b - 1;                   % = 2*k4 + 2, Laguerre polynomial order

if ~isreal(k5) || k5 <= 0
    error('k5 is not real/positive: check that E<0 (bound state).');
end

%% ---------------- UNNORMALIZED RADIAL FUNCTION ----------------
% hypergeom({-n},{b},z) automatically truncates to a degree-n polynomial
% (equivalent to the generalized Laguerre polynomial L_n^(alpha)(z)),
% since -n is a non-positive integer.
Runnorm = @(r) r.^(k4/2) .* exp(-k5*sqrt(r)) .* ...
    arrayfun(@(rr) hypergeom(-n, b, 2*k5*sqrt(rr)), r);

%% ---------------- NORMALIZATION ----------------
% Condition:  int_0^inf |R(r)|^2 r^2 dr = 1
integrand_norm = @(r) (Runnorm(r)).^2 .* r.^2;
I_norm = integral(integrand_norm, 0, Inf, ...
    'RelTol',1e-10, 'AbsTol',1e-13);
Nn = 1/sqrt(I_norm);

% Full normalized radial wave function  R_n(r)
R = @(r) Nn .* Runnorm(r);

%% ---------------- RADIAL PROBABILITY DENSITY ----------------
% rho(r) = r^2 |R_n(r)|^2   (integrates to 1 by construction)
rho = @(r) r.^2 .* (R(r)).^2;

% sanity check
check = integral(rho, 0, Inf, 'RelTol',1e-10,'AbsTol',1e-13);
fprintf('Normalization check: integral rho(r) dr = %.8f  (should be 1)\n', check);

%% ---------------- SHANNON ENTROPY (position space) ----------------
% S_r = - int_0^inf rho(r) * ln(rho(r)) dr
integrand_S = @(r) -rho(r) .* log(rho(r) + eps);   % +eps guards log(0)
S_r = integral(integrand_S, 0, Inf, ...
    'RelTol',1e-10, 'AbsTol',1e-13);

%% ---------------- RESULTS ----------------
fprintf('\n--- Results for n = %d, k4 = %.4f, E = %.4f ---\n', n, k4, E);
fprintf('k5              = %.6f\n', k5);
fprintf('Laguerre order  = %.6f\n', alpha);
fprintf('Normalization N_n = %.8f\n', Nn);
fprintf('Shannon entropy S_r = %.8f\n', S_r);

%% ---------------- (optional) plot ----------------
rr = linspace(1e-6, 60/k5, 2000);
figure;
subplot(2,1,1);
plot(rr, R(rr), 'LineWidth', 1.5);
xlabel('r'); ylabel('R_n(r)'); title(sprintf('Radial wave function (n=%d)', n));
grid on;

subplot(2,1,2);
plot(rr, rho(rr), 'LineWidth', 1.5);
xlabel('r'); ylabel('\rho(r) = r^2|R_n(r)|^2'); title('Radial probability density');
grid on;