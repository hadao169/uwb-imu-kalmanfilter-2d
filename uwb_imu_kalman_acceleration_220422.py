import json
import matplotlib.pyplot as plt
import numpy as np
from numpy.linalg import inv

# --- Configuration ---
DATAFILE = "data_2022_02_23.txt"
MAX_DATA_POINTS = 3600
h = 0.05  # Z-distance (height offset)

# Angle between the coordinate systems of the Decawave UWB system 
# and the Xsens IMU sensor (30 degrees in radians).
ANGLE = 30.0 * np.pi / 180.0

def quaternion_to_rotmat(q0, q1, q2, q3):
    """Convert Quaternion to a 3x3 Rotation Matrix (Hamilton standard)."""
    return np.array([
        [q0**2 + q1**2 - q2**2 - q3**2, 2*(q1*q2 - q0*q3), 2*(q1*q3 + q0*q2)],
        [2*(q1*q2 + q0*q3), q0**2 - q1**2 + q2**2 - q3**2, 2*(q2*q3 - q0*q1)],
        [2*(q1*q3 - q0*q2), 2*(q2*q3 + q0*q1), q0**2 - q1**2 - q2**2 + q3**2]
    ])

def read_measurements():
    """Read UWB position, raw ranges, and IMU data from a JSON text file."""
    posx, posy, posz = [], [], []
    accx, accy, accz = [], [], []
    q0, q1, q2, q3 = [], [], [], []
    # Anchor distance measurements
    a9D84, a14A6, a1B95, a1539 = [], [], [], []
    i = 0   
    with open(DATAFILE, "r") as f:
        lines = f.readlines()
        for line in lines:
            data = json.loads(line)
            # Accelerations (Body Frame)
            imu = data["imu"]
            accx.append(imu["afx"])
            accy.append(imu["afy"])
            accz.append(imu["afz"])
            # Quaternions (Orientation)
            q0.append(imu["q0"])
            q1.append(imu["q1"])
            q2.append(imu["q2"])
            q3.append(imu["q3"])
            # UWB Estimated Positions
            uwb = str(data["uwb"])
            idx1 = uwb.find("est[") + 4
            idx2 = uwb.find(']"')
            meas = uwb[idx1:idx2].split(",")
            posx.append(float(meas[0]))
            posy.append(float(meas[1]))
            posz.append(float(meas[2]))
            
            # Distance measurements to specific Anchor IDs
            anchors = {'9D84': a9D84, '14A6': a14A6, '1B95': a1B95, '1539': a1539}
            for aid, alist in anchors.items():
                idx = uwb.find(aid) 
                if idx >= 0:
                    d3D = float(uwb[idx+21:idx+25])
                    d2D = np.sqrt(max(0, d3D**2 - h**2)) # Convert 3D to 2D plane
                    alist.append(d2D)
                else:
                    alist.append(-1) # Placeholder if measurement is missing
            
            i += 1
            if i == MAX_DATA_POINTS:
                break

    return posx, posy, posz, accx, accy, accz, q0, q1, q2, q3, a9D84, a14A6, a1B95, a1539

def rot_z(angle, vector):
    """Rotate a 3D vector around the Z-axis by a specific angle."""
    rotmat = np.array([
        [np.cos(angle), -1*np.sin(angle), 0],
        [np.sin(angle), np.cos(angle), 0],
        [0, 0, 1]
    ])
    return rotmat @ vector

# --- Main Execution ---

# Load and preprocess data
posx, posy, posz, accx, accy, accz, q0, q1, q2, q3, a9D84, a14A6, a1B95, a1539 = read_measurements()

N = len(posx)
dist = np.zeros((N, 4))
dist[:, 0] = a9D84; dist[:, 1] = a14A6; dist[:, 2] = a1B95; dist[:, 3] = a1539

# Anchor station coordinates (World Frame)
S = np.array([[0, 2], [0, 0], [2, 2], [2, 0]])

# Standard UWB Position Estimates
X_uwb = np.zeros((2, N))
X_uwb[0, :] = posx
X_uwb[1, :] = posy

# Placeholders for calculated positions using different methods
X1 = np.zeros((2, N)) # Method 1: Algebraic linearization
X2 = np.zeros((2, N)) # Method 2: PNS Iterative Loop (Non-linear Least Squares)
n3_list = [] # Steps with only 3 measurements

for n in range(N):
    distn = dist[n, :]
    Sn = S[distn > 0, :]
    dn = distn[distn > 0]
    kn = len(dn)
    
    if kn == 3:
        # Subtract the 3rd circle equation from the first two to solve linearly
        An = np.zeros((2, 2)); Bn = np.zeros((2, 1))
        for k in range(2): 
           An[k, :] = 2 * (Sn[k, :] - Sn[2, :])
           Bn[k, 0] = dn[2]**2 - dn[k]**2 + np.sum(Sn[k, :]**2) - np.sum(Sn[2, :]**2)
        Xn = inv(An) @ Bn 
        X1[:, n] = Xn[:, 0]
        n3_list.append(n) 
    else:
        # Solve using Least Squares (averaging 4 anchor combinations)
        Xsum = np.array([[0, 0]]).T
        for m in range(4):            
            An = np.zeros((3, 2)); Bn = np.zeros((3, 1)); r = 0
            for k in range(4):
               if k != m:
                   An[r, :] = 2 * (Sn[k, :] - Sn[m, :])
                   Bn[r, 0] = dn[m]**2 - dn[k]**2 + np.sum(Sn[k, :]**2) - np.sum(Sn[m, :]**2)
                   r += 1            
            Xnm = inv(An.T @ An) @ An.T @ Bn
            Xsum = Xsum + Xnm
        X1[:, n] = (Xsum / 4)[:, 0]
        
    # PNS Loop: Iteratively improve the estimate until convergence
    X2_est = np.array([1, 1]); dX = np.ones((2, 1)); k_iter = 0
    while np.sqrt(np.sum(dX**2)) > 0.001 and k_iter < 100:
        rn = np.sqrt(np.sum((Sn - X2_est)**2, axis=1, keepdims=True))
        A_jac = (Sn - X2_est) / rn
        B_err = (rn - dn.reshape((kn, 1)))
        dX = inv(A_jac.T @ A_jac) @ A_jac.T @ B_err
        X2_est = X2_est + dX[:, 0]
        k_iter += 1
    X2[:, n] = X2_est     

# --- Kalman Filter (PVAM: Position-Velocity-Acceleration Model) ---

dt = 0.1
# State Transition Matrix (6x6)
# [x, vx, ax, y, vy, ay]
F = np.array([
        [1, dt, 0.5*dt**2, 0, 0, 0],
        [0, 1, dt,         0, 0, 0],
        [0, 0, 1,          0, 0, 0],
        [0, 0, 0, 1, dt, 0.5*dt**2],
        [0, 0, 0, 0, 1, dt],
        [0, 0, 0, 0, 0, 1]])

# Measurement Matrix (4x6) - We measure Position (UWB) and Acceleration (IMU)
H = np.array([
        [1, 0, 0, 0, 0, 0], # x position
        [0, 0, 1, 0, 0, 0], # x acceleration
        [0, 0, 0, 1, 0, 0], # y position
        [0, 0, 0, 0, 0, 1]])# y acceleration

# Process Noise Covariance (Discrete White Noise Model)
s2a_proc = 0.1**2
Q3 = np.array([[0.25*dt**4, 0.5*dt**3, 0.5*dt**2],
               [0.5*dt**3,  dt**2,      dt],
               [0.5*dt**2,  dt,         1]])
Q = np.zeros((6, 6))
Q[:3, :3] = Q3; Q[3:6, 3:6] = Q3
Q *= s2a_proc

# Measurement Source Selection (Using PNS results for position)
z_source = X2 

# Measurement Noise Covariance
R = np.diag([0.2**2, 1.5**2, 0.2**2, 1.5**2]) # [pos_x, acc_x, pos_y, acc_y]

# Initial State
X_state = np.array([[1, 1, 0, 1, 1, 0]]).T
# Initial Covariance Matrix
P_cov = np.diag([100, 100, 100, 100, 100, 100])
           
# Result arrays
xy_KF = np.zeros((2, N))
vxy_KF = np.zeros((2, N))
axy_KF = np.zeros((2, N))
axy_meas = np.zeros((2, N)) # Raw measured accelerations in world frame

for n in range(N):
    # 1. Prediction
    X_pred = F @ X_state
    P_pred = F @ P_cov @ F.T + Q
    
    # 2. Gain Calculation
    K_gain = P_pred @ H.T @ inv(H @ P_pred @ H.T + R)
    
    # 3. IMU Processing: Rotate Body-Frame acceleration to World-Frame
    rot_mat = quaternion_to_rotmat(q0[n], q1[n], q2[n], q3[n])
    a_body = np.array([[accx[n], accy[n], accz[n]]]).T
    a_world = rot_mat @ a_body
    a_aligned = rot_z(ANGLE, a_world) # Align IMU and UWB coordinate systems
    
    axy_meas[:, n] = np.array([a_aligned[0, 0], a_aligned[1, 0]])
    
    # 4. Update
    z_n = np.array([[X_uwb[0, n], a_aligned[0, 0], X_uwb[1, n], a_aligned[1, 0]]]).T
    X_state = X_pred + K_gain @ (z_n - H @ X_pred)
    
    # Store results
    xy_KF[:, n] = X_state[[0, 3], 0]
    vxy_KF[:, n] = X_state[[1, 4], 0]
    axy_KF[:, n] = X_state[[2, 5], 0]
    P_cov = (np.eye(6) - K_gain @ H) @ P_pred

# --- Visualization ---

# Plot 1: Trajectory
plt.figure(figsize=(8, 8))
plt.plot(z_source[0, :1000], z_source[1, :1000], 'k.', label="Measured (PNS)")
plt.plot(xy_KF[0, :1000], xy_KF[1, :1000], 'r.-', label="Fused KF Path")
plt.title("Position Comparison (UWB vs Sensor Fusion)"); plt.grid()
plt.axis('equal'); plt.legend(fontsize=12)

# Plot 2: Speed Estimate
v_mag = np.sqrt(vxy_KF[0, :]**2 + vxy_KF[1, :]**2)
plt.figure(figsize=(8, 4))
plt.plot(v_mag, 'r.', label='KF Estimated Speed')
plt.title("Velocity Profile"); plt.grid(); plt.legend()

# Plot 3: Acceleration Comparison (Raw vs Filtered)
plt.figure(figsize=(8, 8))
plt.subplot(211)
plt.plot(np.sqrt(axy_meas[0,:]**2 + axy_meas[1,:]**2), 'k.', label='Raw IMU Accel')
plt.title("Acceleration Comparison"); plt.grid(); plt.legend()
plt.subplot(212)
plt.plot(np.sqrt(axy_KF[0,:]**2 + axy_KF[1,:]**2), 'r.', label='KF Filtered Accel')
plt.grid(); plt.legend()

plt.show()