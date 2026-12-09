"""Pruebas del nucleo (sin ROS):  python3 test/test_core.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from kalman_fusion_tracker.geometry import (box_sample_points, integrate_yaw,  # noqa: E402
                                            project_to_image, vote_mask_class)
from kalman_fusion_tracker.kalman import Detection, Tracker  # noqa: E402


def rot(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def test_yaw_integration():
    s = [(0.0, 1.0), (0.1, 2.0)]
    assert abs(integrate_yaw(s, 0.0, 0.2) - 0.3) < 1e-9
    assert abs(integrate_yaw([(0.0, 0.5)], 0.05, 0.35) - 0.15) < 1e-9
    assert integrate_yaw([], 0, 1) == 0.0


def test_projection_and_vote():
    mask = np.zeros((100, 100), np.uint8)
    mask[40:60, 40:60] = 3                         # etiqueta 3 -> clase 2
    K = np.array([[100, 0, 50], [0, 100, 50], [0, 0, 1.0]])
    pts = box_sample_points([0, 0, 10], (0, 0, 0, 0), (1, 1, 1))   # cuaternion nulo -> identidad
    u, v, valid = project_to_image(pts, K)
    assert vote_mask_class(mask, u, v, valid) == 2
    assert vote_mask_class(np.zeros_like(mask), u, v, valid) == -1


def run_ego_sim(use_odom, steps=100, dt=0.1, yaw_rate=0.15, ego_speed=5.0, seed=1, sigma_acc=None):
    rng = np.random.default_rng(seed)
    # Sin odometria la velocidad relativa NO es constante al girar -> hace falta mas sigma_acc
    sigma_acc = sigma_acc if sigma_acc is not None else (1.0 if use_odom else 3.0)
    tracker = Tracker(sigma_meas=0.15, sigma_acc=sigma_acc)
    ego_p, psi = np.zeros(2), 0.0
    objs = [dict(p=np.array([15.0, 5.0]), v=np.array([1.5, -0.5]), cls=0),    # peaton
            dict(p=np.array([40.0, -3.0]), v=np.array([-3.0, 0.5]), cls=2)]   # auto
    u = np.array([ego_speed, 0.0])
    confirmed = []
    for _ in range(steps):
        dpsi = yaw_rate * dt
        # avance del mundo
        for o in objs:
            o['p'] = o['p'] + o['v'] * dt
        ego_p = ego_p + rot(psi) @ u * dt
        psi += dpsi
        dets = []
        for o in objs:
            pb = rot(psi).T @ (o['p'] - ego_p) + rng.normal(0, 0.15, 2)
            dets.append(Detection(pb[0], pb[1], 0.5, (1, 1, 1), o['cls']))
        confirmed = tracker.step(dets, dt, dpsi, u if use_odom else (0, 0))
    res = []
    confirmed = [t for t in confirmed if t.id in (0, 1)]       # tracks originales (no espurios)
    assert len(confirmed) == 2, 'se perdio un track original'
    for tr, o in zip(sorted(confirmed, key=lambda t: t.id), objs):
        v_true_body = rot(psi).T @ o['v']
        if not use_odom:
            v_true_body = v_true_body - u            # velocidad relativa
        res.append((tr, np.linalg.norm(tr.kf.x[2:] - v_true_body)))
    return res


def test_ego_motion_ground_velocity():
    res = run_ego_sim(use_odom=True)
    assert len(res) == 2
    for tr, err in res:
        assert err < 0.4, f'error de velocidad {err:.2f} m/s'
    assert [tr.cls for tr, _ in res] == [0, 2]


def test_ego_motion_relative_velocity():
    res = run_ego_sim(use_odom=False)
    for tr, err in res:
        assert err < 1.0, f'error de velocidad relativa {err:.2f} m/s'


def test_ids_persist_with_dropouts():
    rng = np.random.default_rng(3)
    tr = Tracker()
    ids = set()
    for k in range(50):
        dets = [Detection(10 + 1.0 * k * 0.1 + rng.normal(0, .1), 2 + rng.normal(0, .1), 0, (1, 1, 1), 0)]
        if k % 9 == 4:
            dets = []                              # oclusion de 1 frame
        for t in tr.step(dets, 0.1):
            ids.add(t.id)
    assert len(ids) == 1, ids


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('OK  ', name)
    for use_odom in (True, False):
        print(f'\nSimulacion con ego-movimiento (odom={use_odom}):')
        for tr, err in run_ego_sim(use_odom):
            print(f'  track {tr.id} clase={tr.cls} v_est=({tr.kf.x[2]:+.2f},{tr.kf.x[3]:+.2f}) '
                  f'error={err:.2f} m/s')
