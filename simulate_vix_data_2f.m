function [sim_data, X] = simulate_vix_data_2f(true_params, num_years, Probs, Z1, Z2ind)

% generates one dataset for the 2-factor model

eta_omega = true_params.eta_omega; epsilon_omega = true_params.epsilon_omega;
beta_omega = true_params.beta_omega; delta_omega = true_params.delta_omega;
eta_gamma = true_params.eta_gamma; epsilon_gamma = true_params.epsilon_gamma;
beta_gamma = true_params.beta_gamma; delta_gamma = true_params.delta_gamma;
nu = true_params.nu;
sigma_futures = true_params.sigma_futures;
sigma_calls = true_params.sigma_calls;

k1 = true_params.k1; k2 = true_params.k2;
theta = true_params.theta; rho = true_params.rho;
m_Q1 = true_params.m_Q1; m_Q2 = true_params.m_Q2;
m_P1 = true_params.m_P1; m_P2 = true_params.m_P2;
sigma1 = true_params.sigma1; sigma2 = true_params.sigma2;

N_days = 252 * num_years + 1;
N_days = round(N_days);
dt = 1/252; delta_vix = 30/365;

% Simulate the State Process under P
a1 = exp(-k1*dt);
a2 = exp(-k2*dt);
v1_dt  = sigma1^2 * (1 - exp(-2*k1*dt)) / (2*k1);
v2_dt  = sigma2^2 * (1 - exp(-2*k2*dt)) / (2*k2);
cov12_dt = rho * sigma1 * sigma2 * (1 - exp(-(k1+k2)*dt)) / (k1 + k2);
Sigma_dt = [v1_dt, cov12_dt; cov12_dt, v2_dt];
L_dt = chol(Sigma_dt, 'lower');

X1 = zeros(N_days,1); X2 = zeros(N_days,1);
X1(1) = m_P1; X2(1) = m_P2;
for i = 2:N_days
    eps12 = L_dt * randn(2,1);
    X1(i) = m_P1 + (X1(i-1) - m_P1)*a1 + eps12(1);
    X2(i) = m_P2 + (X2(i-1) - m_P2)*a2 + eps12(2);
end
X = [X1, X2]'; % 2 x N_days matrix

maturity_days = [10, 20, 30, 60, 90,120, 150, 180, 210, 240, 270];
xi0_vals      = [0.0236, 0.0257, 0.0280, 0.0303, 0.0350, 0.0384, 0.0418, ...
                 0.0550, 0.0581,  0.0600, 0.0629];
rates         = [0.05, 0.0513, 0.0546, 0.0566, 0.0549, 0.0562, 0.0561, ...
                 0.0559, 0.056, 0.0562, 0.0552];
N_gauss_legendre = 20;
all_results = cell(N_days, numel(maturity_days));

denom = (1-theta)^2 + theta^2 + 2*rho*theta*(1-theta);
alpha_theta      = 1 / sqrt(denom);
alphaThetaSquared = alpha_theta^2;

for m = 1:numel(maturity_days)
    days_to_exp = maturity_days(m);
    T1 = days_to_exp/365;
    T2 = T1 + delta_vix;
    xi0  = xi0_vals(m);
    rate = rates(m);
    
    omega = eta_omega * exp(-epsilon_omega * T1) + beta_omega * exp(-delta_omega * T1);
    gamma = eta_gamma * exp(-epsilon_gamma * T1) + beta_gamma * exp(-delta_gamma * T1);
    gamma = gamma / (1 + gamma);
    
    [T_nodes, w_nodes] = lgwt(N_gauss_legendre, T1, T2);
    
    d1 = exp(-k1 * (T_nodes - T1)); d2 = exp(-k2 * (T_nodes - T1));
    d1sq = exp(-2*k1 * (T_nodes - T1)); d2sq = exp(-2*k2 * (T_nodes - T1));
    d12  = exp(-(k1+k2)*(T_nodes - T1));
    
    Var1_T1 = sigma1^2 * (1 - exp(-2*k1*T1)) / (2*k1);
    Var2_T1 = sigma2^2 * (1 - exp(-2*k2*T1)) / (2*k2);
    Cov12_T1 = rho * sigma1 * sigma2 * (1 - exp(-(k1+k2)*T1)) / (k1 + k2);
    
    sd1_T1 = sqrt(Var1_T1); sd2_T1 = sqrt(Var2_T1);
    rho12 = Cov12_T1 / (sd1_T1 * sd2_T1);
    Z2 = rho12 * Z1 + sqrt(max(1 - rho12^2, 0)) * Z2ind;
    
    h_tT = alphaThetaSquared * ( ...
             (1-theta)^2 * d1sq * Var1_T1 + ...
              theta^2     * d2sq * Var2_T1 + ...
             2*theta*(1-theta) * d12 * Cov12_T1 );

    for i = 1:N_days
        mu1 = X1(i) * exp(-k1*T1) + m_Q1 * (1 - exp(-k1*T1));
        mu2 = X2(i) * exp(-k2*T1) + m_Q2 * (1 - exp(-k2*T1));
        
        X1_nodes = mu1 + sd1_T1 * Z1;
        X2_nodes = mu2 + sd2_T1 * Z2;
        
        Xpart = (1-theta) * (d1 * X1_nodes.') + theta * (d2 * X2_nodes.');
        x_tT  = alpha_theta * Xpart;
        
        f_tT = (1 - gamma) * exp( omega * x_tT - 0.5 * omega^2 * h_tT ) + ...
                         gamma * exp(   nu * x_tT - 0.5 * nu^2 * h_tT );
        
        V_integral = xi0 * (w_nodes.' * f_tT);
        VIX2_nodes = (10000 / delta_vix) * V_integral;
        VIX_nodes  = sqrt(max(VIX2_nodes, 0));

        Fut = sum(Probs .* VIX_nodes);

        m_low = 0.9; m_high = 2.0;

        Kmin = round(m_low  * Fut);
        Kmax = round(m_high * Fut);
        strikes = (Kmin:Kmax).';
        S = numel(strikes);

        if S > 0
            payoff_tT = max(bsxfun(@minus, VIX_nodes, strikes), 0);
            call_prices = exp(-rate * T1) * (payoff_tT * Probs.');
            
            Vols  = zeros(S,1); Vegas = zeros(S,1);
            for kIdx = 1:S
                K = strikes(kIdx);
                Vol = blkimpv(Fut, K, rate, T1, call_prices(kIdx));
                if isnan(Vol) || isinf(Vol) || Vol <= 0, Vol = 1e-4; end
                Vols(kIdx) = Vol;
                vega_k = blsvega(Fut, K, rate, T1, Vol, rate);
                if ~isfinite(vega_k) || vega_k <= 0, vega_k = eps; end
                Vegas(kIdx) = vega_k;
            end
            scaled_call_prices = call_prices ./ Vegas;
        else
            call_prices = []; Vols = []; Vegas = []; scaled_call_prices = [];
        end
        
        subtab = table( ...
            repmat(i, S, 1), repmat(days_to_exp, S, 1), strikes, ...
            call_prices, repmat(rate, S, 1), repmat(Fut,  S, 1), ...
            Vols, Vegas, scaled_call_prices, ...
            'VariableNames', {'sim_day','days','strike','price','rate','futures', ...
                              'imp_vols','vegas','scaled_prices'} );
        all_results{i, m} = subtab;
    end
end

simulated_data_two_factor = cell2table(all_results, ...
    'RowNames', strcat("day", string(1:N_days)), ...
    'VariableNames', strcat("maturity", string(1:numel(maturity_days))));

z_timeseries = cell(N_days, 1);
vegas_timeseries = cell(N_days, 1);

for row = 1:N_days
    daily_futures = zeros(numel(maturity_days), 1);
    daily_calls = cell(numel(maturity_days), 1);
    daily_vegas = cell(numel(maturity_days), 1);
    for col = 1:numel(maturity_days)
        sub_table = simulated_data_two_factor{row, col}{1};
        daily_futures(col) = log(max(sub_table.futures(1), 1e-6));
        daily_calls{col} = sub_table.scaled_prices;
        daily_vegas{col} = sub_table.vegas;
    end
    daily_calls = cell2mat(daily_calls);
    z_futures = daily_futures + sigma_futures * randn(size(daily_futures));
    z_calls = daily_calls + sigma_calls * randn(size(daily_calls));
    z_timeseries{row} = [z_futures; z_calls];
    vegas_timeseries{row} = cell2mat(daily_vegas);
end

sim_data.simulated_data_table = simulated_data_two_factor;
sim_data.z_timeseries = z_timeseries;
sim_data.vegas_timeseries = vegas_timeseries;
sim_data.maturity_days = maturity_days;
sim_data.xi0_vals = xi0_vals;
sim_data.rates = rates;
sim_data.N_gauss_legendre = N_gauss_legendre;
sim_data.dt = dt;
sim_data.total_obs = sum(cellfun(@numel, z_timeseries(2:end)));
end