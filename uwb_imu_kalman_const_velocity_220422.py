import json
import matplotlib.pyplot as plt
import numpy as np
from numpy.linalg import inv

# --- Configuration ---
DATAFILE = "data_2022_02_23.txt"
MAX_DATA_POINTS = 3600
h = 0.05  # Height offset (Z-distance)


def read_measurements():
    """Read UWB and IMU measurement data from a text file."""
    i = 0
    posx, posy = [], []
    # Distance measurements to specific anchors
    a9D84, a14A6, a1B95, a1539 = [], [], [], []
    with open(DATAFILE, "r") as f:
        lines = f.readlines()
        for line in lines:
            data = json.loads(line)
            uwb = str(data["uwb"])
            # Estimated position from Decawave
            idx1 = uwb.find("est[") + 4
            idx2 = uwb.find(']"')
            meas = uwb[idx1:idx2].split(",")
            posx.append(float(meas[0]))
            posy.append(float(meas[1]))

            # Parsing distances for each Anchor ID
            id1 = uwb.find('9D84')
            if id1 >= 0:
                d3D = float(uwb[id1+21:id1+25])
                d2D = np.sqrt(max(0, d3D**2 - h**2))  # 3D to 2D
                a9D84.append(d2D)
            else:
                a9D84.append(-1)

            id2 = uwb.find('14A6')
            if id2 >= 0:
                d3D = float(uwb[id2+21:id2+25])
                d2D = np.sqrt(max(0, d3D**2 - h**2))
                a14A6.append(d2D)
            else:
                a14A6.append(-1)

            id3 = uwb.find('1B95')
            if id3 >= 0:
                d3D = float(uwb[id3+21:id3+25])
                d2D = np.sqrt(max(0, d3D**2 - h**2))
                a1B95.append(d2D)
            else:
                a1B95.append(-1)

            id4 = uwb.find('1539')
            if id4 >= 0:
                d3D = float(uwb[id4+21:id4+25])
                d2D = np.sqrt(max(0, d3D**2 - h**2))
                a1539.append(d2D)
            else:
                a1539.append(-1)

            i += 1
            if i == MAX_DATA_POINTS:
                break
    return posx, posy, a9D84, a14A6, a1B95, a1539


# Load data
posx, posy, a9D84, a14A6, a1B95, a1539 = read_measurements()
N = len(posx)
print(N)
dist = np.zeros((N, 4))
dist[:, 0] = a9D84
dist[:, 1] = a14A6
dist[:, 2] = a1B95
dist[:, 3] = a1539

# Anchor positions (X, Y)
S = np.array([[0, 2], [0, 0], [2, 2], [2, 0]])

# Placeholders for results
X_raw = np.zeros((2, N))
X_raw[0, :] = posx
X_raw[1, :] = posy
X1 = np.zeros((2, N))  # Method 1 (Linearized)
X2 = np.zeros((2, N))  # Method 2 (PNS Loop) - Point-to-Node Search
n3 = []  # Indices with only 3 anchors

# --- Position Calculation Logic ---
for n in range(N):
    distn = dist[n, :]
    Sn = S[distn > 0, :]
    dn = distn[distn > 0]
    kn = len(dn)

    if kn == 3:
        An = np.zeros((2, 2))
        Bn = np.zeros((2, 1))
        for k in range(2):
            An[k, :] = 2 * (Sn[k, :] - Sn[2, :])
            Bn[k, 0] = dn[2]**2 - dn[k]**2 + \
                np.sum(Sn[k, :]**2) - np.sum(Sn[2, :]**2)
        Xn = inv(An) @ Bn
        X1[:, n] = Xn[:, 0]
        n3.append(n)
    else:
        Xn_sum = np.array([[0, 0]]).T
        for m in range(4):
            An = np.zeros((3, 2))
            Bn = np.zeros((3, 1))
            r = 0
            for k in range(4):
                if k != m:
                    An[r, :] = 2 * (Sn[k, :] - Sn[m, :])
                    Bn[r, 0] = dn[m]**2 - dn[k]**2 + \
                        np.sum(Sn[k, :]**2) - np.sum(Sn[m, :]**2)
                    r += 1
            Xnm = inv(An.T @ An) @ An.T @ Bn
            Xn_sum = Xn_sum + Xnm
        X1[:, n] = (Xn_sum / 4)[:, 0]

    # PNS Iterative Loop
    X2n = np.array([1, 1])
    dX2 = np.ones((2, 1))
    k_iter = 0
    while np.sqrt(np.sum(dX2**2)) > 0.001 and k_iter < 100:
        rn = np.sqrt(np.sum((Sn - X2n)**2, axis=1, keepdims=True))
        A = (Sn - X2n) / rn
        B = (rn - dn.reshape((kn, 1)))
        dX2 = inv(A.T @ A) @ A.T @ B
        X2n = X2n + dX2[:, 0]
        k_iter += 1
    X2[:, n] = X2n

# --- Standard Kalman Filter (KF) ---
dt = 0.1
F = np.array([[1, dt, 0, 0], [0, 1, 0, 0], [0, 0, 1, dt], [0, 0, 0, 1]])
H_kf = np.array([[1, 0, 0, 0], [0, 0, 1, 0]])
s2a = 0.5**2
Q = np.array([[dt**4/4, dt**3/2, 0, 0], [dt**3/2, dt**2, 0, 0],
             [0, 0, dt**4/4, dt**3/2], [0, 0, dt**3/2, dt**2]]) * s2a

z_src = X2  # Using PNS as input for KF
R_kf = np.diag([0.2**2, 0.2**2])
Xp = np.array([[1, 1, 1, 1]]).T
Pp = np.diag([100, 100, 100, 100])
xyK = np.zeros((2, N))
vxyK = np.zeros((2, N))

for n in range(N):
    Xm = F @ Xp
    Pm = F @ Pp @ F.T + Q
    K = Pm @ H_kf.T @ inv(H_kf @ Pm @ H_kf.T + R_kf)
    zn = np.array([z_src[:, n]]).T
    Xp = Xm + K @ (zn - H_kf @ Xm)
    xyK[:, n] = Xp[[0, 2], 0]
    vxyK[:, n] = Xp[[1, 3], 0]
    Pp = (np.eye(4) - K @ H_kf) @ Pm

# --- Extended Kalman Filter (EKF) ---
s2d = 0.2**2
Xp_ekf = np.array([[1, 1, 1, 1]]).T
print(Xp_ekf)
Pp_ekf = np.diag([100, 100, 100, 100])
xyK2 = np.zeros((2, N))
vxyK2 = np.zeros((2, N))

for n in range(N):
    Xm = F @ Xp_ekf
    xym = Xm[[0, 2], 0]
    Pm = F @ Pp_ekf @ F.T + Q
    distn = dist[n, :]
    Sn = S[distn > 0, :]
    zn = distn[distn > 0]
    kn = len(zn)
    h_dist = np.sqrt(np.sum((xym - Sn)**2, axis=1, keepdims=True))
    yn = zn.reshape((kn, 1)) - h_dist
    H_jac = np.zeros((kn, 4))
    H_jac[:, [0, 2]] = (xym - Sn) / h_dist
    R_ekf = np.eye(kn) * s2d
    K = Pm @ H_jac.T @ inv(R_ekf + H_jac @ Pm @ H_jac.T)
    Xp_ekf = Xm + K @ yn
    xyK2[:, n] = Xp_ekf[[0, 2], 0]
    vxyK2[:, n] = Xp_ekf[[1, 3], 0]
    Pp_ekf = (np.eye(4) - K @ H_jac) @ Pm

# --- FIGURE 1: Trajectory Comparison ---
plt.figure(1, figsize=(8, 8))
plt.plot(z_src[0, 0:300], z_src[1, 0:300], 'k.', label="Measured (PNS)")
plt.plot(X_raw[0, 0:300], X_raw[1, 0:300], 'y.', label="Measured (PNS)")
plt.plot(xyK[0, 0:300], xyK[1, 0:300], 'r.', label="Standard KF")
plt.plot(xyK2[0, 0:300], xyK2[1, 0:300], 'g.', label="EKF")
plt.title("Trajectory Comparison")
plt.grid()
plt.axis('equal')
plt.legend()

# --- FIGURE 2: Geometric Trilateration at point k ---
k_step = n3[0] - 6 if n3 else 83
t_circle = np.linspace(0, 2 * np.pi, 100)
plt.figure(2, figsize=(8, 8))
for i in range(4):
    if dist[k_step, i] > 0:
        plt.plot(S[i, 0] + dist[k_step, i] * np.cos(t_circle), S[i, 1] +
                 dist[k_step, i] * np.sin(t_circle), label=f"Anchor {i}")
plt.plot(z_src[0, k_step], z_src[1, k_step],
         'ko', markersize=6, label='Measured')
plt.plot(xyK[0, k_step], xyK[1, k_step], 'ro', markersize=6, label="KF")
plt.plot(xyK2[0, k_step], xyK2[1, k_step], 'go', markersize=6, label="EKF")
plt.title(f"Trilateration Geometry at step {k_step}")
plt.grid()
plt.axis('equal')
plt.legend()

# --- FIGURE 3: Velocity Comparison ---
plt.figure(3, figsize=(10, 6))
plt.subplot(211)
plt.plot(np.sqrt(vxyK[0, :]**2 + vxyK[1, :]**2), 'r.', label='KF Speed')
plt.grid()
plt.legend()
plt.subplot(212)
plt.plot(np.sqrt(vxyK2[0, :]**2 + vxyK2[1, :]**2), 'g.', label='EKF Speed')
plt.grid()
plt.legend()

plt.show()
