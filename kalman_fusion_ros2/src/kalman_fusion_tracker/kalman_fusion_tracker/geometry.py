"""Utilidades geometricas puras (numpy), sin ROS."""
import bisect

import numpy as np


def quat_to_rot(x, y, z, w):
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:                       # cuaternion sin inicializar (0,0,0,0) -> identidad
        return np.eye(3)
    s = 2.0 / n
    xx, yy, zz = s * x * x, s * y * y, s * z * z
    xy, xz, yz = s * x * y, s * x * z, s * y * z
    wx, wy, wz = s * w * x, s * w * y, s * w * z
    return np.array([[1 - (yy + zz), xy - wz, xz + wy],
                     [xy + wz, 1 - (xx + zz), yz - wx],
                     [xz - wy, yz + wx, 1 - (xx + yy)]])


def transform_to_matrix(tf):
    """geometry_msgs/TransformStamped -> matriz 4x4 (p_target = T @ p_source)."""
    t, q = tf.transform.translation, tf.transform.rotation
    T = np.eye(4)
    T[:3, :3] = quat_to_rot(q.x, q.y, q.z, q.w)
    T[:3, 3] = [t.x, t.y, t.z]
    return T


def integrate_yaw(samples, t0, t1):
    """Integra la velocidad angular z (rad/s) entre t0 y t1 con retencion de orden cero.
    samples: lista ordenada de (t, wz)."""
    if t1 <= t0 or not samples:
        return 0.0
    ts = [s[0] for s in samples]
    ws = [s[1] for s in samples]
    edges = [t0] + [t for t in ts if t0 < t < t1] + [t1]
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        idx = max(bisect.bisect_right(ts, a) - 1, 0)
        total += ws[idx] * (b - a)
    return total


def box_sample_points(center, quat_xyzw, size):
    """9 puntos dentro del bbox 3D: centro + 8 esquinas al 25% del tamano."""
    offs = np.array([[0, 0, 0]] + [[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)],
                    dtype=float)
    local = offs * (0.25 * np.asarray(size, dtype=float))
    R = quat_to_rot(*quat_xyzw)
    return np.asarray(center, dtype=float) + local @ R.T


def project_to_image(pts_cam, K, min_depth=0.3):
    X, Y, Z = pts_cam[:, 0], pts_cam[:, 1], pts_cam[:, 2]
    valid = Z > min_depth
    Zs = np.where(valid, Z, 1.0)
    u = K[0, 0] * X / Zs + K[0, 2]
    v = K[1, 1] * Y / Zs + K[1, 2]
    return u, v, valid


def decode_label_image(data, height, width, step, encoding, is_bigendian=False):
    enc = encoding.lower()
    if enc in ('mono8', '8uc1'):
        dtype = np.dtype(np.uint8)
    elif enc in ('mono16', '16uc1'):
        dtype = np.dtype('>u2' if is_bigendian else '<u2')
    else:
        raise ValueError(f'Encoding de mascara no soportado: {encoding} (usa mono8 o mono16)')
    arr = np.frombuffer(data, dtype=dtype).reshape(height, step // dtype.itemsize)
    return arr[:, :width]


def vote_mask_class(mask, u, v, valid, scale_x=1.0, scale_y=1.0, min_votes=2):
    """Voto mayoritario de la etiqueta de mascara bajo los puntos proyectados.
    Devuelve indice de clase = etiqueta-1, o -1 si no hay suficientes votos."""
    h, w = mask.shape
    ui = np.round(u * scale_x).astype(int)
    vi = np.round(v * scale_y).astype(int)
    inside = valid & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    labels = mask[vi[inside], ui[inside]]
    labels = labels[labels > 0]
    if labels.size < min_votes:
        return -1
    vals, counts = np.unique(labels, return_counts=True)
    return int(vals[np.argmax(counts)]) - 1
