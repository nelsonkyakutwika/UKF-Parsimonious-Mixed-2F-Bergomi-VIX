function [negLogL, X_updated] = ukf_loglik_optimized_2f(params, ...
    sim_data, Probs, Z1, Z2ind, k1, k2, theta, rho, ...
    m_Q1, m_Q2, m_P1, m_P2, sigma1, sigma2)

eta_omega     = params(1); epsilon_omega = params(2); beta_omega    = params(3);
delta_omega   = params(4); eta_gamma     = params(5); epsilon_gamma = params(6);
beta_gamma    = params(7); delta_gamma   = params(8); nu            = params(9);
sigma_futures = params(10); sigma_calls   = params(11);

z_timeseries = sim_data.z_timeseries;
vegas_timeseries = sim_data.vegas_timeseries;
maturity_days = sim_data.maturity_days;
xi0_vals = sim_data.xi0_vals;
rates = sim_data.rates;
N_gauss_legendre = sim_data.N_gauss_legendre;
dt = sim_data.dt;
simulated_data_table = sim_data.simulated_data_table;
N_days = numel(z_timeseries);
N_maturities = numel(maturity_days);
delta_vix = 30/365;
 
L = 2;
alpha = 1.0; beta = 2; kappa = 0;
lambda = alpha^2*(L + kappa) - L; 
spread = L + lambda;
W0_m = lambda/spread;  W0_c = W0_m + (1 - alpha^2 + beta); 
Wi   = 1/(2*spread); 
weights_m = [W0_m, Wi*ones(1,2*L)];
weights_c = [W0_c, Wi*ones(1,2*L)];
Spts = 2*L + 1; 
negLogL = 0.0;

a1 = exp(-k1*dt); a2 = exp(-k2*dt);
A  = diag([a1, a2]);
mP = [m_P1; m_P2];

v1_dt    = sigma1^2 * (1 - exp(-2*k1*dt)) / (2*k1);
v2_dt    = sigma2^2 * (1 - exp(-2*k2*dt)) / (2*k2);
cov12_dt = rho * sigma1 * sigma2 * (1 - exp(-(k1+k2)*dt)) / (k1 + k2);
Qproc    = [v1_dt, cov12_dt; cov12_dt, v2_dt];

X_updated = zeros(L, N_days);
X_updated(:, 1) = mP;
P_updated = zeros(L, L, N_days);
P_updated(:,:,1) = 1e-4 * eye(L); 

maturity_details = cell(1, N_maturities);
denom = (1-theta)^2 + theta^2 + 2*rho*theta*(1-theta);
alpha_theta = 1 / sqrt(denom);
alphaThetaSquared = alpha_theta^2;

for m = 1:N_maturities
    s = struct();
    T1 = maturity_days(m)/365;
    s.T1 = T1; s.rate = rates(m); s.xi0 = xi0_vals(m);
    s.omega = eta_omega * exp(-epsilon_omega*T1) + beta_omega * exp(-delta_omega*T1);
    gamma_val = eta_gamma * exp(-epsilon_gamma*T1) + beta_gamma * exp(-delta_gamma*T1);
    s.gamma = gamma_val / (1 + gamma_val);
    [T_nodes, w_nodes] = lgwt(N_gauss_legendre, T1, T1 + delta_vix);
    s.w_nodes = w_nodes;
    s.d1 = exp(-k1*(T_nodes - T1)); s.d2 = exp(-k2*(T_nodes - T1));
    s.d1sq = exp(-2*k1*(T_nodes - T1)); s.d2sq = exp(-2*k2*(T_nodes - T1));
    s.d12  = exp(-(k1+k2)*(T_nodes - T1));
    s.Var1_T1 = sigma1^2 * (1 - exp(-2*k1*T1))/(2*k1);
    s.Var2_T1 = sigma2^2 * (1 - exp(-2*k2*T1))/(2*k2);
    s.Cov12_T1 = rho*sigma1*sigma2*(1 - exp(-(k1+k2)*T1))/(k1 + k2);
    sd1_T1 = sqrt(max(s.Var1_T1, 0)); sd2_T1 = sqrt(max(s.Var2_T1, 0));
    rho12 = s.Cov12_T1 / max(sd1_T1*sd2_T1, eps);
    rho12 = max(min(rho12, 0.999999), -0.999999);
    s.Z2 = rho12*Z1 + sqrt(1 - rho12^2)*Z2ind;
    s.h_tT = alphaThetaSquared * ( (1-theta)^2 * s.d1sq * s.Var1_T1 + ...
        theta^2 * s.d2sq * s.Var2_T1 + 2*theta*(1-theta) * s.d12 * s.Cov12_T1);
    maturity_details{m} = s;
end

for n = 2:N_days
    x_prev = X_updated(:,n-1);
    P_prev = P_updated(:,:,n-1);
    
    x_pred = A*(x_prev - mP) + mP;
    P_pred = A*P_prev*A' + Qproc;
    P_pred = (P_pred + P_pred.')/2;
    
    [S_chol, pd] = chol(P_pred, 'lower');
    if pd>0, S_chol = chol(P_pred + 1e-8*eye(L),'lower'); end
    
    SigmaMat = sqrt(spread) * S_chol;
    Xi = zeros(L, Spts);
    Xi(:,1) = x_pred;
    Xi(:,2:1+L)   = x_pred + SigmaMat;
    Xi(:,2+L:end) = x_pred - SigmaMat;
    
    z = z_timeseries{n};
    numFut  = N_maturities;
    numMeas = numel(z);
    numCalls= numMeas - numFut;
    
    Z_sigma_points_futures = zeros(numFut,  Spts);
    Z_sigma_points_calls   = zeros(numCalls,Spts);
    call_row_start = 1;
    
    for m = 1:N_maturities
        md = maturity_details{m};
        
        mu1_T1 = Xi(1,:)*exp(-k1*md.T1) + m_Q1*(1 - exp(-k1*md.T1));
        mu2_T1 = Xi(2,:)*exp(-k2*md.T1) + m_Q2*(1 - exp(-k2*md.T1));

        VIX_nodes_MS = compute_vix_nodes_all_sigmas_2f( ...
            mu1_T1, mu2_T1, sqrt(max(md.Var1_T1,0)), sqrt(max(md.Var2_T1,0)), ...
            md.d1, md.d2, theta, md.w_nodes, md.xi0, md.omega, nu, md.gamma, ...
            Z1, md.Z2, alpha_theta, md.h_tT);

        fut_sigma = Probs * VIX_nodes_MS;
        Z_sigma_points_futures(m, :) = fut_sigma;

        sub_table = simulated_data_table{n, m}{1};
        strikes = sub_table.strike(:);
        nK = numel(strikes);
        
        if nK > 0
            for kIdx = 1:nK
                K = strikes(kIdx);
                payoff_MS = max(VIX_nodes_MS - K, 0);
                Z_sigma_points_calls(call_row_start + kIdx - 1, :) = ...
                    exp(-md.rate*md.T1) * (Probs * payoff_MS);
            end
            call_row_start = call_row_start + nK;
        end
    end
    
    Z_sigma_points_futures_log = log(max(Z_sigma_points_futures, 1e-6));
    vegas = vegas_timeseries{n};
    Z_sigma_points_calls_scaled = Z_sigma_points_calls;
    if ~isempty(vegas) && numCalls > 0
        Z_sigma_points_calls_scaled = Z_sigma_points_calls ./ max(vegas, 1e-8);
    end
    
    Z_sigma_joint   = [Z_sigma_points_futures_log; Z_sigma_points_calls_scaled];
    z_pred_joint    = Z_sigma_joint * weights_m.';
    innov_joint     = z - z_pred_joint; % Joint innovation vector
    
    R_diag  = [repmat(sigma_futures^2, numFut, 1); repmat(sigma_calls^2, numCalls, 1)];
    R_joint = diag(R_diag);
    
    D  = Z_sigma_joint - z_pred_joint;
    S  = (D .* weights_c) * D.' + R_joint; % Joint innovation covariance
    S  = (S + S.')/2;
    
    jitter = 1e-8; max_tries = 5;
    [U, pd] = chol(S,'upper');

    while pd~=0 && max_tries > 0
        S = S + jitter*eye(size(S,1)); [U,pd] = chol(S,'upper');
        jitter=jitter*10; max_tries = max_tries - 1;
    end
    if pd~=0, negLogL=1e10; return; end
    
    logdetS = 2*sum(log(diag(U)));
    maha_dist = innov_joint' * (S \ innov_joint);
    nll_day = 0.5 * (logdetS + maha_dist + numMeas*log(2*pi));
    negLogL = negLogL + nll_day; 
    
    dx = Xi - x_pred;
    C  = (dx .* weights_c) * D.';
    K_gain = C / S; 
    x_upd  = x_pred + K_gain * innov_joint; 
    P_upd  = P_pred - K_gain * S * K_gain.';
    
    X_updated(:,n)   = x_upd;
    P_updated(:,:,n) = (P_upd + P_upd.')/2;
end
end