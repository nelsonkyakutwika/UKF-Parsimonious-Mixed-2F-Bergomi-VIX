function VIX_nodes_MS = compute_vix_nodes_all_sigmas_2f( ...
    mu1_T1, mu2_T1, sd1_T1, sd2_T1, ...
    d1, d2, theta, w_nodes, xi0, omega, nu, gamma, ...
    Z1, Z2, alpha_theta, h_tT)


% Returns VIX_nodes_MS (M x S): VIX level for each quant point (rows)
% and sigma point (columns) for a given maturity

% Sizes
S = numel(mu1_T1);   % # sigma points
M = numel(Z1);       % # quantization points
N = numel(d1);       % # GL nodes

X1_nodes_MS = sd1_T1 * Z1 + mu1_T1;  % (M x S)
X2_nodes_MS = sd2_T1 * Z2 + mu2_T1;  % (M x S)

A3 = reshape(d1,  [N 1 1]);         % (N x 1 x 1)
B3 = reshape(X1_nodes_MS, [1 M S]); % (1 x M x S)
C3 = reshape(d2,  [N 1 1]);         % (N x 1 x 1)
D3 = reshape(X2_nodes_MS, [1 M S]); % (1 x M x S)
Xmix = (1-theta) * (A3 .* B3) + theta * (C3 .* D3);  % (N x M x S)
x_tT = alpha_theta * Xmix;                            % (N x M x S)

H = reshape(h_tT, [N 1 1]);

f_mat = (1 - gamma) * exp(omega * x_tT - 0.5 * omega^2 * H) + ...
                     gamma * exp(nu * x_tT - 0.5 * nu^2 * H);

W = reshape(w_nodes, [N 1 1]);                 % (N x 1 x 1)
V_integral = squeeze(sum(W .* f_mat, 1));    % (M x S)

delta_vix = 30/365;
VIX2_MS = (10000 / delta_vix) * (xi0 * V_integral);  % (M x S)
VIX2_MS = max(VIX2_MS, 0);
VIX_nodes_MS = sqrt(VIX2_MS);                   % (M x S)
end