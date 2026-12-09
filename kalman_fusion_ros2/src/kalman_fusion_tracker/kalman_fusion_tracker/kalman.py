"""
Nucleo del tracker (sin dependencias de ROS, facil de probar).

Se trabaja en el marco del VEHICULO (base_link), que se mueve. Por eso el paso de
prediccion compensa el movimiento propio:

    p' = Rt (p + v*dt - u*dt)      v' = Rt v
    Rt = R(dpsi)^T,   dpsi = giro del vehiculo en dt (IMU),   u = velocidad propia (odom)

Estado: x = [px, py, vx, vy].
 - Con u conocido (odometria): v es la velocidad del objeto respecto al SUELO (ejes del vehiculo).
 - Con u = 0 (sin odometria):  v es la velocidad RELATIVA objeto-vehiculo.
"""
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class Detection:
    x: float
    y: float
    z: float = 0.0
    size: tuple = (0.0, 0.0, 0.0)
    cls: int = -1          # -1 = desconocida


class KalmanCV:
    def __init__(self, z0, sigma_meas, sigma_acc, sigma_v0):
        self.x = np.array([z0[0], z0[1], 0.0, 0.0])
        self.P = np.diag([sigma_meas**2, sigma_meas**2, sigma_v0**2, sigma_v0**2])
        self.H = np.hstack([np.eye(2), np.zeros((2, 2))])
        self.R = np.eye(2) * sigma_meas**2
        self.sigma_acc = sigma_acc

    @staticmethod
    def _F_cv(dt):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        return F

    def _Q(self, dt):
        q = self.sigma_acc**2
        a, b, c = dt**4 / 4, dt**3 / 2, dt**2
        return q * np.array([[a, 0, b, 0],
                             [0, a, 0, b],
                             [b, 0, c, 0],
                             [0, b, 0, c]])

    def predict(self, dt, dpsi=0.0, ego_vel=(0.0, 0.0)):
        c, s = np.cos(dpsi), np.sin(dpsi)
        Rt = np.array([[c, s], [-s, c]])
        F = np.zeros((4, 4))
        F[0:2, 0:2] = Rt
        F[0:2, 2:4] = dt * Rt
        F[2:4, 2:4] = Rt
        b = np.zeros(4)
        b[0:2] = -dt * (Rt @ np.asarray(ego_vel, dtype=float))
        self.x = F @ self.x + b
        self.P = F @ self.P @ F.T + self._Q(dt)

    def mahalanobis2(self, z):
        y = np.asarray(z) - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        return float(y @ np.linalg.solve(S, y))

    def update(self, z):
        y = np.asarray(z) - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        A = np.eye(4) - K @ self.H
        self.P = A @ self.P @ A.T + K @ self.R @ K.T      # forma de Joseph

    def predict_future(self, horizon, step):
        """Posicion futura sin mediciones, en el marco actual del vehiculo.
        Devuelve lista de (t, pos[2], cov_pos[2x2])."""
        x, P = self.x.copy(), self.P.copy()
        F, Q = self._F_cv(step), self._Q(step)
        out = []
        for k in range(1, max(1, int(round(horizon / step))) + 1):
            x = F @ x
            P = F @ P @ F.T + Q
            out.append((k * step, x[:2].copy(), P[:2, :2].copy()))
        return out


class Track:
    def __init__(self, track_id, det, kf_params, n_confirm):
        self.id = track_id
        self.kf = KalmanCV([det.x, det.y], **kf_params)
        self.votes = Counter()
        self.z = det.z
        self.size = det.size
        self.hits = 1
        self.misses = 0
        self.confirmed = self.hits >= n_confirm
        self._vote(det.cls)

    def _vote(self, cls):
        if cls >= 0:
            self.votes[cls] += 1

    @property
    def cls(self):
        return self.votes.most_common(1)[0][0] if self.votes else -1

    @property
    def cls_confidence(self):
        if not self.votes:
            return 0.0
        return self.votes.most_common(1)[0][1] / sum(self.votes.values())


class Tracker:
    def __init__(self, sigma_meas=0.2, sigma_acc=1.5, sigma_v0=5.0, n_confirm=3,
                 max_misses=5, gate_chi2=9.21, class_mismatch_penalty=4.0):
        self.kf_params = dict(sigma_meas=sigma_meas, sigma_acc=sigma_acc, sigma_v0=sigma_v0)
        self.n_confirm = n_confirm
        self.max_misses = max_misses
        self.gate_chi2 = gate_chi2
        self.mismatch_penalty = class_mismatch_penalty
        self.tracks = []
        self._next_id = 0

    def reset(self):
        self.tracks = []

    def step(self, detections, dt, dpsi=0.0, ego_vel=(0.0, 0.0)):
        # 1) prediccion con compensacion de ego-movimiento
        for t in self.tracks:
            t.kf.predict(dt, dpsi, ego_vel)

        # 2) costos con gating
        BIG = 1e6
        n_t, n_d = len(self.tracks), len(detections)
        cost = np.full((n_t, n_d), BIG)
        for i, t in enumerate(self.tracks):
            for j, d in enumerate(detections):
                d2 = t.kf.mahalanobis2((d.x, d.y))
                if d2 < self.gate_chi2:
                    pen = (self.mismatch_penalty
                           if (t.cls >= 0 and d.cls >= 0 and t.cls != d.cls) else 0.0)
                    cost[i, j] = d2 + pen

        # 3) asignacion hungara
        used_t, used_d = set(), set()
        if n_t and n_d:
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols):
                if cost[i, j] >= BIG:
                    continue
                t, d = self.tracks[i], detections[j]
                t.kf.update((d.x, d.y))
                t._vote(d.cls)
                t.z, t.size = d.z, d.size
                t.hits += 1
                t.misses = 0
                if t.hits >= self.n_confirm:
                    t.confirmed = True
                used_t.add(i)
                used_d.add(j)

        # 4) sin deteccion -> miss
        for i, t in enumerate(self.tracks):
            if i not in used_t:
                t.misses += 1

        # 5) detecciones nuevas -> tracks tentativos
        for j, d in enumerate(detections):
            if j not in used_d:
                self.tracks.append(Track(self._next_id, d, self.kf_params, self.n_confirm))
                self._next_id += 1

        # 6) limpieza
        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]
        return [t for t in self.tracks if t.confirmed]
