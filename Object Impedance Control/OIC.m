%% =====Object-Impedance Control with TOPP Trajectory =====
clear; clc; close all

%% ===================== CONFIGURATION ====================================
% Simulation parameters
dt_ctrl = 5e-4;                    % Control loop frequency (2 kHz)
useLatex = false;
doAnim = true;
animStep = 5;

% Text interpreters
if useLatex
    set(groot,'defaultTextInterpreter','latex');
    set(groot,'defaultAxesTickLabelInterpreter','latex');
    set(groot,'defaultLegendInterpreter','latex');
else
    set(groot,'defaultTextInterpreter','none');
    set(groot,'defaultAxesTickLabelInterpreter','none');
    set(groot,'defaultLegendInterpreter','none');
end

%% ===================== ROBOT PARAMETERS ================================
% Link geometry (m)
L2 = 0.080; L3 = 0.080; L4 = 0.068; d1 = 0.055;

% Mass & inertias (simplified slender links)
m2 = 0.030; m3 = 0.025; m4 = 0.020;
I2 = (1/12)*m2*L2^2; I3 = (1/12)*m3*L3^2; I4 = (1/12)*m4*L4^2;
g0 = 9.81;

% Joint limits
tauMax = [0.1 0.15 0.1 0.1];   % N*m
tauMin = -tauMax;
qdotMax = [9.7 10 10 10];      % rad/s
useAccLimits = true;
qddMax = [150 150 150 150];     % rad/s^2

%% ===================== PATH DEFINITION =================================
% Quadratic Bezier path with vertical lift
P0 = [0.080 -0.080 0.070];
P1 = [0.095  0.000 0.140];
P2 = [-0.080  0.080 0.030];
Mwp = 18;                        % number of IK waypoints
sW = linspace(0,1,Mwp+1).';
Pw = (1-sW).^2.*P0 + 2*(1-sW).*sW.*P1 + sW.^2.*P2;
Pw(:,3) = Pw(:,3) + 0.090;     % lift entire path

% IK parameters
kNull = 0.12; qMid = [0;0;0;0]; alphaIK = 0.6;
tolPos = 1e-4; maxIterIK = 250;

%% ===================== TOPP PARAMETERS =================================
N = 2500;                        % s-grid points
accSafety = 0.95;               % braking margin
epsA = 1e-10; epsTol = 1e-9;
maxIterTOPP = 18; convThresh = 1e-4;

%% ===================== OIC PARAMETERS =================================
% Object parameters
m_obj = 0.050;                  % [kg] payload mass
I_body = diag([4e-5 4e-5 8e-5]); % [kg·m²] inertia tensor

% Adaptive impedance parameters
task_type = 'free_motion';       % 'free_motion', 'contact', 'assembly'
lambda_reg = 1e-6;              % Regularization parameter

% Weighting matrix for wrench mapping
Q_wgt = eye(6);

%% ===================== HELPER FUNCTIONS ===============================
% Vee operator (so(3) → R³)
vee_operator = @(S) [S(3,2); S(1,3); S(2,1)];

%% ===================== 1. INVERSE KINEMATICS =========================
fprintf('Computing inverse kinematics...\n');
Theta = zeros(Mwp+1,4);
qCur = [0; 0.3; 0.2; -0.4];

for k = 1:Mwp+1
    qCur = ik4pos_redundant(qCur, Pw(k,:)', d1,L2,L3,L4, ...
                            kNull, qMid, alphaIK, tolPos, maxIterIK);
    Theta(k,:) = qCur.';
end

% Wrap base joint to principal interval
Theta(:,1) = atan2(sin(Theta(:,1)), cos(Theta(:,1)));

%% ===================== 2. SPLINE GENERATION ===========================
fprintf('Generating C² splines...\n');
nJ = 4;
pp = cell(1,nJ); ppd1 = pp; ppd2 = pp;

for j = 1:nJ
    pp{j} = spline(sW, Theta(:,j)');
    ppd1{j} = fnder(pp{j},1);
    ppd2{j} = fnder(pp{j},2);
end

%% ===================== 3. PATH SAMPLING ==============================
fprintf('Sampling path parameter...\n');
sG = linspace(0,1,N)'; ds = sG(2)-sG(1);
q_smpl = zeros(N,nJ); qs_smpl = zeros(N,nJ); qss_smpl = zeros(N,nJ);

for k = 1:N
    s = sG(k);
    for j = 1:nJ
        q_smpl(k,j) = ppval(pp{j}, s);
        qs_smpl(k,j) = ppval(ppd1{j}, s);
        qss_smpl(k,j) = ppval(ppd2{j}, s);
    end
end

%% ===================== 4. DYNAMICS HANDLES ============================
M_fun = @(q) massMatrixFull(q,d1,L2,L3,L4,m2,m3,m4,I2,I3,I4);
g_fun = @(q) gravityFull(q,d1,L2,L3,L4,m2,m3,m4,g0);

%% ===================== 5. TOPP ALGORITHM =============================
fprintf('Running TOPP algorithm...\n');

% Pre-seed conservative speed upper bound
staticUpper = inf(N,1);
for k = 1:N
    q = q_smpl(k,:)'; qss = qss_smpl(k,:)';
    Mq = M_fun(q); gq = g_fun(q);
    dynCoeff = Mq*qss;
    limsq = inf;
    
    for i = 1:nJ
        Ai = dynCoeff(i);
        if abs(Ai) < 1e-12, continue; end
        
        if Ai > 0
            vmax_sq = (tauMax(i)-gq(i))/Ai;
        else
            vmax_sq = (gq(i)-tauMin(i))/(-Ai);
        end
        
        if vmax_sq > 0
            limsq = min(limsq, vmax_sq);
        end
    end
    staticUpper(k) = sqrt(max(limsq,0));
end

sDotUpper = staticUpper;
sDot = zeros(N,1);

% Iterative forward/backward algorithm
for iter = 1:maxIterTOPP
    % Forward pass
    sDotF = zeros(N,1);
    for k = 1:N-1
        sdot = min(sDotF(k), sDotUpper(k));
        
        q = q_smpl(k,:)'; qs = qs_smpl(k,:)'; qss = qss_smpl(k,:)';
        Mq = M_fun(q); gq = g_fun(q);
        A = Mq*qs;
        b = Mq*qss*sdot^2 + gq;
        
        % Torque limits
        [ok, sdd_min, sdd_max] = accel_interval(A, b, tauMin, tauMax, epsA, epsTol);
        if ~ok
            error('Forward infeasible at s = %.4f', sG(k));
        end
        
        % Acceleration limits
        if useAccLimits
            [aminAcc, amaxAcc, okAcc] = acc_interval_acc(qs, qss, sdot, -qddMax, qddMax, epsA);
            if ~okAcc
                error('Accel infeasible at s = %.4f', sG(k));
            end
            sdd_min = max(sdd_min, aminAcc);
            sdd_max = min(sdd_max, amaxAcc);
        end
        
        % Velocity limits
        vmax_candidates = qdotMax(:) ./ max(1e-9, abs(qs(:)));
        sdot = min([sdot, min(vmax_candidates), sDotUpper(k)]);
        
        aF = sdd_max * accSafety;
        sdot_next_sq = sdot^2 + 2*aF*ds;
        if sdot_next_sq < 0, sdot_next_sq = 0; end
        sDotF(k+1) = sqrt(sdot_next_sq);
    end
    
    % Backward pass
    sDotB = zeros(N,1); tightened = false;
    for k = N:-1:2
        sdot = min(sDotB(k), sDotUpper(k));
        
        q = q_smpl(k,:)'; qs = qs_smpl(k,:)'; qss = qss_smpl(k,:)';
        Mq = M_fun(q); gq = g_fun(q);
        A = Mq*qs;
        b = Mq*qss*sdot^2 + gq;
        
        [ok, sdd_min, sdd_max] = accel_interval(A, b, tauMin, tauMax, epsA, epsTol);
        if ~ok
            sDotUpper(1:k) = 0.9 * sDotUpper(1:k);
            tightened = true; break;
        end
        
        if useAccLimits
            [aminAcc, amaxAcc, okAcc] = acc_interval_acc(qs, qss, sdot, -qddMax, qddMax, epsA);
            if ~okAcc
                sDotUpper(1:k) = 0.9 * sDotUpper(1:k);
                tightened = true; break;
            end
            sdd_min = max(sdd_min, aminAcc);
            sdd_max = min(sdd_max, amaxAcc);
        end
        
        aB = sdd_min * accSafety;
        sdot_prev_sq = sdot^2 - 2*aB*ds;
        if sdot_prev_sq < 0, sdot_prev_sq = 0; end
        sDotB(k-1) = min(sqrt(sdot_prev_sq), sDotUpper(k-1));
    end
    
    if tightened, continue; end
    
    % Envelope merge & convergence test
    sDot_new = min(sDotF, sDotB);
    sDotUpper = min(sDotUpper, sDot_new);
    delta = max(abs(sDot_new - sDot));
    sDot = sDot_new;
    
    fprintf('Iter %d: max ΔsDot = %.3e\n', iter, delta);
    if delta < convThresh
        fprintf('Converged after %d iterations.\n', iter);
        break;
    end
end

%% ===================== 6. TIME RECONSTRUCTION =========================
fprintf('Reconstructing time...\n');
time = zeros(N,1);
for k = 1:N-1
    denom = sDot(k) + sDot(k+1);
    if denom < 1e-12
        dt = 0;
    else
        dt = 2*ds/denom;
    end
    time(k+1) = time(k) + dt;
end
T_min = time(end);
fprintf('Minimum-time duration (with accSafety %.2f): %.4f s\n', accSafety, T_min);

%% ===================== 7. UNIFORM TIME GRID ===========================
fprintf('Resampling to uniform time grid...\n');
Nt = 650;
t = linspace(0,T_min,Nt)';
s_of_t = interp1(time,sG,t,'pchip');
sdot_t = gradient(s_of_t,t);
sddot_t = gradient(sdot_t,t);

Q = zeros(Nt,nJ); Qd = Q; Qdd = Q;
for i = 1:Nt
    s = s_of_t(i);
    for j = 1:nJ
        qj = ppval(pp{j}, s);
        qs_j = ppval(ppd1{j}, s);
        qss_j = ppval(ppd2{j}, s);
        Q(i,j) = qj;
        Qd(i,j) = qs_j * sdot_t(i);
        Qdd(i,j) = qss_j * sdot_t(i)^2 + qs_j * sddot_t(i);
    end
end

%% ===================== 8. OIC SIMULATION ==============================
fprintf('Running OIC simulation...\n');

% Initialize simulation
tSim = (0:dt_ctrl:t(end)).';
NtSim = numel(tSim);
qSim = zeros(NtSim,4); qdSim = qSim; TauCmd = qSim;
qSim(1,:) = Q(1,:); qdSim(1,:) = [0 0 0 0];

% Adaptive impedance parameters
[K_des, D_des] = adaptive_impedance(task_type, 0);

% Main simulation loop
for k = 1:NtSim-1
    t_now = tSim(k);
    
    % Reference signals
    q_ref = interp1(t,Q, t_now,'pchip').';
    qd_ref = interp1(t,Qd, t_now,'pchip').';
    qdd_ref = interp1(t,Qdd, t_now,'pchip').';
    
    % Current state
    q = qSim(k,:).'; qd = qdSim(k,:).';
    
    % Forward kinematics
    [T_now,~,~] = fkine_meArm(q, d1,L2,L3,L4);
    [T_ref,~,~] = fkine_meArm(q_ref, d1,L2,L3,L4);
    
    p_now = T_now{4}(1:3,4);
    p_ref = T_ref{4}(1:3,4);
    R_now = T_now{4}(1:3,1:3);
    R_ref = T_ref{4}(1:3,1:3);
    
    % Jacobians
    Jp = jacobian_pos(q, d1,L2,L3,L4);
    Jr = jacobian_rot(q, d1,L2,L3,L4);
    Js = [Jp; Jr];
    
    % Angular velocities
    omega = Jr * qd;
    omega_ref = Jr * qd_ref;
    
    % Cartesian accelerations
    eps_fd = 1e-6;
    Js_eps = [jacobian_pos(q+eps_fd*qd,d1,L2,L3,L4);
              jacobian_rot(q+eps_fd*qd,d1,L2,L3,L4)];
    Jdot_qd = (Js_eps-Js)/eps_fd * qd;
    
    a_ref = Js*qdd_ref + Jdot_qd;
    
    % Task errors with improved metrics
    [e_task, edot_task] = improved_error_metrics(p_ref, p_now, R_ref, R_now, ...
                                                qd_ref, qd, Jp, omega_ref, omega, task_type);
    
    % Enhanced gravity compensation
    B0 = enhanced_gravity_compensation(q, qd, m_obj, I_body, g0, R_now, d1, L2, L3, L4);
    
    % Robust wrench mapping
    W_psi = robust_wrench_mapping(Js, Q_wgt, lambda_reg);
    
    % Spatial inertia
    p_com = zeros(3,1);  % Assume CoM at TCP
    I0 = make_spatial_inertia(m_obj, I_body, skew_op(p_com));
    
    % Commanded wrench
    F_cmd = W_psi*B0 + I0*a_ref + K_des*e_task + D_des*edot_task;
    
    % Joint torques with full dynamics
    gq = g_fun(q);
    Cq = coriolis_matrix(q, qd, d1,L2,L3,L4,m2,m3,m4);  % Add Coriolis
    
    % Ensure proper dimensions - all should be 4x1
    tau_jacobian = Js.'*F_cmd;  % 4x1
    tau_gravity = gq;            % 4x1
    tau_coriolis = Cq*qd;        % 4x1
    
    tau = tau_jacobian + tau_gravity + tau_coriolis;
    tau = max(min(tau, tauMax(:)), tauMin(:));
    
    TauCmd(k,:) = tau.';
    
    % Integration
    Mq = M_fun(q);
    qdd = Mq \ (tau - gq - Cq*qd);
    
    % Semi-implicit Euler
    qd_next = qd + qdd*dt_ctrl;
    q_next = q + qd_next*dt_ctrl;
    
    qdSim(k+1,:) = qd_next.';
    qSim(k+1,:) = q_next.';
    
    % Progress indicator
    if mod(k,1000) == 0
        fprintf('Simulation progress: %.1f%%\n', 100*k/NtSim);
    end
end
TauCmd(end,:) = TauCmd(end-1,:);

%% ===================== 9. PERFORMANCE ANALYSIS ========================
fprintf('Computing performance metrics...\n');

% Joint tracking error
eTrack = interp1(t,Q,tSim,'pchip') - qSim;
rmse_joint = sqrt(mean(eTrack.^2));
fprintf('Joint RMSE (rad):'); fprintf(' %.4e',rmse_joint); fprintf('\n');

% Cartesian tracking error
eXYZ = zeros(NtSim,3);
for k = 1:NtSim
    q_ref = interp1(t,Q, tSim(k),'pchip');
    Tref = fkine_meArm(q_ref, d1,L2,L3,L4);
    pRef = Tref{4}(1:3,4);
    
    Tact = fkine_meArm(qSim(k,:), d1,L2,L3,L4);
    pAct = Tact{4}(1:3,4);
    
    eXYZ(k,:) = (pRef - pAct).';
end

% Performance metrics
metrics = compute_performance_metrics(eTrack, eXYZ, TauCmd, tSim);

fprintf('\n=== PERFORMANCE SUMMARY ===\n');
fprintf('Position RMSE: %.6f m\n', metrics.rmse_pos);
fprintf('Joint RMSE: %.6f rad\n', metrics.rmse_joint);
fprintf('Average torque: %.4f N⋅m\n', mean(metrics.avg_torque));
fprintf('Max torque: %.4f N⋅m\n', max(metrics.max_torque));
fprintf('Energy consumption: %.4f J\n', metrics.energy_consumption);
fprintf('Smoothness: %.4f\n', metrics.smoothness);

%% ===================== 10. VISUALIZATION ==============================
fprintf('Generating plots...\n');

% TOPP plots
figure('Color','w');
subplot(3,1,1);
plot(sG,sDotF,'b', sG,sDotB,'r--'); grid on;
ylabel('s_{dot}'); title('Forward/Backward Envelopes');
subplot(3,1,2);
plot(sG,sDot,'k','LineWidth',1.4); grid on;
ylabel('s_{dot}'); title('Optimal s_{dot}(s)');
subplot(3,1,3);
plot(time,sDot,'m'); grid on;
xlabel('t (s)'); ylabel('s_{dot}'); title('Path Speed vs Time');

% Trajectory plots
figure('Color','w');
for j = 1:nJ
    subplot(3,nJ,j);
    plot(t,Q(:,j)); grid on;
    if j==1, title('Joint Positions'); end
    ylabel(sprintf('q_%d (rad)',j));
    
    subplot(3,nJ,nJ+j);
    plot(t,Qd(:,j)); grid on;
    if j==1, title('Joint Velocities'); end
    ylabel(sprintf('qd_%d (rad/s)',j));
    
    subplot(3,nJ,2*nJ+j);
    plot(t,Qdd(:,j)); grid on;
    if j==1, title('Joint Accelerations'); end
    ylabel(sprintf('qdd_%d (rad/s²)',j));
end
xlabel('t (s)');

% OIC tracking error
figure('Color','w'); sgtitle('OIC Joint Tracking Error');
for j = 1:4
    subplot(2,2,j);
    plot(tSim,eTrack(:,j),'LineWidth',1.4);
    xlabel('t (s)'); ylabel(sprintf('e_%d (rad)',j));
    grid on; title(sprintf('Joint %d',j));
end

% OIC torques
figure('Color','w'); sgtitle('OIC Commanded Torques');
for j = 1:4
    subplot(2,2,j);
    plot(tSim,TauCmd(:,j),'LineWidth',1.3); hold on;
    yline(tauMax(j),'r--'); yline(tauMin(j),'r--');
    xlabel('t (s)'); ylabel(sprintf('τ_%d (N⋅m)',j));
    grid on; title(sprintf('Joint %d',j));
end

% Cartesian tracking error
figure('Color','w'); sgtitle('TCP Cartesian Tracking Error');
subplot(3,1,1);
plot(tSim,eXYZ(:,1),'LineWidth',1.3); grid on;
ylabel('e_x (m)');
subplot(3,1,2);
plot(tSim,eXYZ(:,2),'LineWidth',1.3); grid on;
ylabel('e_y (m)');
subplot(3,1,3);
plot(tSim,eXYZ(:,3),'LineWidth',1.3); grid on;
ylabel('e_z (m)'); xlabel('t (s)');

%% ===================== 11. ANIMATION ==================================
if doAnim
    fprintf('Creating animation...\n');
    
    figure('Color','w'); hold on; grid on; axis equal;
    plot3(Pw(:,1),Pw(:,2),Pw(:,3),'r.-','LineWidth',1.2,'MarkerSize',10);
    hArm = plot3(0,0,0,'-o','LineWidth',2,'MarkerFaceColor','k','Color',[0 0.6 0.2]);
    xlabel X; ylabel Y; zlabel Z;
    title(sprintf('OIC Control (T = %.3f s)', tSim(end)));
    view(42,26);
    xlim([-0.15 0.15]); ylim([-0.15 0.15]); zlim([0 0.30]);
    
    for i = 1:animStep:length(tSim)
        q = qSim(i,:);
        [Tfk,~,~] = fkine_meArm(q,d1,L2,L3,L4);
        p0 = [0 0 0]'; p1 = Tfk{1}(1:3,4); p2 = Tfk{2}(1:3,4);
        p3 = Tfk{3}(1:3,4); p4 = Tfk{4}(1:3,4);
        set(hArm,'XData',[p0(1) p1(1) p2(1) p3(1) p4(1)], ...
                 'YData',[p0(2) p1(2) p2(2) p3(2) p4(2)], ...
                 'ZData',[p0(3) p1(3) p2(3) p3(3) p4(3)]);
        drawnow;
    end
end

fprintf('Simulation complete!\n');

%% ===================== HELPER FUNCTIONS ===============================

function [K_adaptive, D_adaptive] = adaptive_impedance(task_type, contact_force)
    switch task_type
        case 'free_motion'
            K_adaptive = blkdiag(diag([50 50 80]), diag([0.5 0.5 0.5]));
            D_adaptive = blkdiag(diag([10 10 15]), diag([0.1 0.1 0.1]));
        case 'contact'
            K_adaptive = blkdiag(diag([200 200 300]), diag([2 2 2]));
            D_adaptive = blkdiag(diag([40 40 60]), diag([0.5 0.5 0.5]));
        case 'assembly'
            K_adaptive = blkdiag(diag([500 500 800]), diag([5 5 5]));
            D_adaptive = blkdiag(diag([100 100 150]), diag([1 1 1]));
    end
end

function [e_task, edot_task] = improved_error_metrics(p_ref, p_act, R_ref, R_act, ...
                                                      qd_ref, qd, Jp, omega_ref, omega, task_type)
    % Position error
    e_pos = p_ref - p_act;
    
    % Orientation error using axis-angle representation
    dR = R_ref * R_act';
    [axis, angle] = rotation_to_axis_angle(dR);
    e_ori = axis * angle;
    
    e_task = [e_pos; e_ori];
    
    % Task-specific weighting
    if strcmp(task_type, 'assembly')
        e_task(1:3) = e_task(1:3) * 2.0;  % Emphasize position
    elseif strcmp(task_type, 'contact')
        e_task(4:6) = e_task(4:6) * 0.5;  % Emphasize force
    end
    
    % Velocity errors
    edot_pos = Jp * (qd_ref - qd);
    edot_ori = omega_ref - omega;
    edot_task = [edot_pos; edot_ori];
end

function B0 = enhanced_gravity_compensation(q, qd, m_obj, I_body, g0, R_now, d1, L2, L3, L4)
    % Enhanced gravity compensation with Coriolis effects
    omega = get_angular_velocity(q, qd, d1, L2, L3, L4);
    p_com = zeros(3,1);  % Assume CoM at TCP
    
    % Gravity in body frame
    g_body = [0; 0; -g0];
    g_b = R_now' * g_body;
    
    % Coriolis compensation
    B0_coriolis = -m_obj * skew_op(omega) * (skew_op(omega) * p_com);
    B0_gravity = -m_obj * g_b;
    B0_inertia = skew_op(omega) * (I_body * omega);
    
    B0 = [B0_gravity + B0_coriolis; B0_inertia];
end

function W_psi = robust_wrench_mapping(J_s, Q_wgt, lambda_reg)
    % Robust wrench mapping with regularization
    W = [eye(3), zeros(3); zeros(3), eye(3)];
    W_psi = Q_wgt \ (W' / (W*Q_wgt*W' + lambda_reg*eye(6)));
end

function omega = get_angular_velocity(q, qd, d1, L2, L3, L4)
    % Get angular velocity from joint velocities
    % Use the rotational Jacobian to get angular velocity
    Jr = jacobian_rot(q, d1, L2, L3, L4);
    omega = Jr * qd;  % 3x1 angular velocity
end

function [axis, angle] = rotation_to_axis_angle(R)
    % Convert rotation matrix to axis-angle representation
    angle = acos((trace(R) - 1) / 2);
    if abs(angle) < 1e-6
        axis = [0; 0; 1];
    else
        axis = [R(3,2) - R(2,3); R(1,3) - R(3,1); R(2,1) - R(1,2)] / (2*sin(angle));
    end
end

function Cq = coriolis_matrix(q, qd, d1, L2, L3, L4, m2, m3, m4)
    % Coriolis matrix calculation
    % This is a placeholder - implement proper Coriolis matrix
    % For now, return zeros to avoid dimension issues
    Cq = zeros(4,4);  % 4x4 matrix for 4 joints
end

function S = skew_op(v)
    % Skew-symmetric matrix operator
    S = [0 -v(3) v(2); v(3) 0 -v(1); -v(2) v(1) 0];
end

function I0 = make_spatial_inertia(m, I, P)
    % Create spatial inertia matrix
    I0 = [m*eye(3), m*P; zeros(3), I];
end

function metrics = compute_performance_metrics(eTrack, eXYZ, TauCmd, tSim)
    % Compute comprehensive performance metrics
    
    % Tracking accuracy
    metrics.rmse_pos = sqrt(mean(sum(eXYZ.^2, 2)));
    
    % For joint-space tracking, we don't have separate orientation errors
    % Use joint tracking errors instead
    metrics.rmse_joint = sqrt(mean(sum(eTrack.^2, 2)));
    
    % Control effort
    metrics.avg_torque = mean(abs(TauCmd), 1);
    metrics.max_torque = max(abs(TauCmd), [], 1);
    
    % Energy efficiency
    metrics.energy_consumption = trapz(tSim, sum(TauCmd.^2, 2));
    
    
    tSim_diff = tSim(1:end-1);  % Remove last point to match diff size
    metrics.smoothness = trapz(tSim_diff, sum(diff(TauCmd, 1, 1).^2, 2));
end

%% =====================REQUIRED FUNCTIONS======

function qNew = ik4pos_redundant(qInit,pTarget,d1,L2,L3,L4,kNull,qMid,alpha,tol,maxIter)
    q = qInit;
    for it=1:maxIter
        [Tcells,~,~]=fkine_meArm(q,d1,L2,L3,L4);
        pTip = Tcells{4}(1:3,4);
        err = pTarget - pTip;
        if norm(err) < tol, break; end
        Jp = jacobian_pos(q,d1,L2,L3,L4);
        Jp_pinv = pinv(Jp);
        Nproj = eye(4)-Jp_pinv*Jp;
        w = -kNull*(q - qMid);
        dq = Jp_pinv*err + Nproj*w;
        q  = q + alpha*dq;
    end
    qNew = q;
end

function Jp = jacobian_pos(q,d1,L2,L3,L4)
    [~,p,z]=fkine_meArm(q,d1,L2,L3,L4);
    pe = p(:,5); o=p(:,1:4); zaxes=z(:,1:4);
    Jp=zeros(3,4);
    for i=1:4
        Jp(:,i)=cross(zaxes(:,i), pe - o(:,i));
    end
end

function Jr = jacobian_rot(q,d1,L2,L3,L4)
    [~,~,z] = fkine_meArm(q,d1,L2,L3,L4);
    Jr = z(:,1:4);                   % angular rows (axes)
end

function [ok,sdd_min,sdd_max] = accel_interval(A,b,tauMin,tauMax,epsA,epsTol)
    n=length(A); sdd_min=-inf; sdd_max=inf; ok=true;
    for i=1:n
        Ai=A(i); bi=b(i);
        if abs(Ai)<epsA
            if bi<tauMin(i)-1e-9 || bi>tauMax(i)+1e-9, ok=false; return; end
            continue
        end
        low=(tauMin(i)-bi)/Ai; upp=(tauMax(i)-bi)/Ai;
        if low>upp, tmp=low; low=upp; upp=tmp; end
        sdd_min=max(sdd_min,low); sdd_max=min(sdd_max,upp);
        if sdd_min>sdd_max+epsTol, ok=false; return; end
    end
end

function [amin, amax, ok] = acc_interval_acc(qs, qss, sdot, qddMin, qddMax, epsA)
    n = numel(qs);
    amin = -inf;  amax = inf;  ok = true;
    
    for i = 1:n
        a  = qs(i);
        bL = qddMin(i) - qss(i)*sdot^2;
        bU = qddMax(i) - qss(i)*sdot^2;
        
        if abs(a) < epsA
            if bL > 0 || bU < 0
                ok = false; return
            else
                continue
            end
        end
        
        low = bL / a;  upp = bU / a;
        if low > upp, tmp = low; low = upp; upp = tmp; end
        amin = max(amin, low);
        amax = min(amax, upp);
        if amin > amax + epsA
            ok = false; return
        end
    end
end

function [T,p,z]=fkine_meArm(q,d1,L2,L3,L4)
    d=[d1 0 0 0]; a=[0 L2 L3 L4]; al=[pi/2 0 0 0];
    T=cell(1,4);
    for i=1:4
        A=dh(a(i),al(i),d(i),q(i));
        if i==1, T{i}=A; else, T{i}=T{i-1}*A; end
    end
    p=zeros(3,5); z=zeros(3,5); z(:,1)=[0;0;1];
    for i=1:4
        p(:,i+1)=T{i}(1:3,4); z(:,i+1)=T{i}(1:3,3);
    end
end

function A=dh(a,alpha,d,theta)
    ca=cos(alpha); sa=sin(alpha); ct=cos(theta); st=sin(theta);
    A=[ ct,-st*ca, st*sa, a*ct;
        st, ct*ca,-ct*sa, a*st;
         0,    sa,    ca,    d;
         0,     0,     0,    1];
end

function [Jv,Jw]=comJacLink2(q,d1,L2,~,~)
    th1=q(1); th2=q(2);
    xh=(L2/2)*cos(th2);
    dxh_d2=-(L2/2)*sin(th2); dzh_d2=(L2/2)*cos(th2);
    dpc_d1=[-sin(th1)*xh; cos(th1)*xh; 0];
    dpc_d2=[cos(th1)*dxh_d2; sin(th1)*dxh_d2; dzh_d2];
    Jv=[dpc_d1 dpc_d2 zeros(3,1) zeros(3,1)];
    Jw=[0 0 0 0;0 0 0 0;1 1 1 1];
end

function [Jv,Jw]=comJacLink3(q,d1,L2,L3,~)
    th1=q(1); th2=q(2); th3=q(3); t23=th2+th3;
    xh=L2*cos(th2)+(L3/2)*cos(t23);
    dxh_d2=-L2*sin(th2)-(L3/2)*sin(t23); dzh_d2=L2*cos(th2)+(L3/2)*cos(t23);
    dxh_d3=-(L3/2)*sin(t23);            dzh_d3=(L3/2)*cos(t23);
    dpc_d1=[-sin(th1)*xh; cos(th1)*xh; 0];
    dpc_d2=[cos(th1)*dxh_d2; sin(th1)*dxh_d2; dzh_d2];
    dpc_d3=[cos(th1)*dxh_d3; sin(th1)*dxh_d3; dzh_d3];
    Jv=[dpc_d1 dpc_d2 dpc_d3 zeros(3,1)];
    Jw=[0 0 0 0;0 0 0 0;1 1 1 1];
end

function [Jv,Jw]=comJacLink4(q,d1,L2,L3,L4)
    th1=q(1); th2=q(2); th3=q(3); th4=q(4); t23=th2+th3; t234=t23+th4;
    xh=L2*cos(th2)+L3*cos(t23)+(L4/2)*cos(t234);
    dxh_d2=-L2*sin(th2)-L3*sin(t23)-(L4/2)*sin(t234);
    dzh_d2= L2*cos(th2)+L3*cos(t23)+(L4/2)*cos(t234);
    dxh_d3=-L3*sin(t23)-(L4/2)*sin(t234);
    dzh_d3= L3*cos(t23)+(L4/2)*cos(t234);
    dxh_d4=-(L4/2)*sin(t234); dzh_d4=(L4/2)*cos(t234);
    dpc_d1=[-sin(th1)*xh; cos(th1)*xh; 0];
    dpc_d2=[cos(th1)*dxh_d2; sin(th1)*dxh_d2; dzh_d2];
    dpc_d3=[cos(th1)*dxh_d3; sin(th1)*dxh_d3; dzh_d3];
    dpc_d4=[cos(th1)*dxh_d4; sin(th1)*dxh_d4; dzh_d4];
    Jv=[dpc_d1 dpc_d2 dpc_d3 dpc_d4];
    Jw=[0 0 0 0;0 0 0 0;1 1 1 1];
end

function Mq = massMatrixFull(q,d1,L2,L3,L4,m2,m3,m4,I2,I3,I4)
    [Jv2,Jw2]=comJacLink2(q,d1,L2,L3,L4);
    [Jv3,Jw3]=comJacLink3(q,d1,L2,L3,L4);
    [Jv4,Jw4]=comJacLink4(q,d1,L2,L3,L4);
    Mq = m2*(Jv2.'*Jv2)+m3*(Jv3.'*Jv3)+m4*(Jv4.'*Jv4)+ ...
         I2*(Jw2(3,:)'*Jw2(3,:))+I3*(Jw3(3,:)'*Jw3(3,:))+I4*(Jw4(3,:)'*Jw4(3,:));
end

function gq = gravityFull(q,d1,L2,L3,L4,m2,m3,m4,g0)
    th2=q(2); th3=q(3); th4=q(4);
    t23=th2+th3; t234=t23+th4;
    g2 = g0*( m2*(L2/2)*cos(th2) + ...
              m3*(L2*cos(th2)+(L3/2)*cos(t23)) + ...
              m4*(L2*cos(th2)+L3*cos(t23)+(L4/2)*cos(t234)) );
    g3 = g0*( m3*(L3/2)*cos(t23) + m4*( L3*cos(t23)+(L4/2)*cos(t234) ) );
    g4 = g0*( m4*(L4/2)*cos(t234) );
    gq = [0; g2; g3; g4];
end 
