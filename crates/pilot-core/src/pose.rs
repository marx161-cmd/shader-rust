//! pilot/lifted/pose.py -- the functions the driver uses (verbatim maths; quaternions (x, y, z, w)).
pub type V3 = [f64; 3];
pub type Q = [f64; 4];

pub fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
pub fn dot(a: V3, b: V3) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
pub fn norm(a: V3) -> f64 { dot(a, a).sqrt() }
pub fn unit(a: V3) -> V3 {
    let n = norm(a);
    if n > 1e-12 { [a[0] / n, a[1] / n, a[2] / n] } else { [0.0, 0.0, 1.0] }
}
pub fn sub(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
pub fn add(a: V3, b: V3) -> V3 { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
pub fn scale(a: V3, k: f64) -> V3 { [a[0] * k, a[1] * k, a[2] * k] }
pub fn lerp3(a: V3, b: V3, u: f64) -> V3 {
    [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u]
}
pub fn angle(a: V3, b: V3) -> f64 { dot(unit(a), unit(b)).clamp(-1.0, 1.0).acos() }

pub fn qmul(a: Q, b: Q) -> Q {
    let [ax, ay, az, aw] = a;
    let [bx, by, bz, bw] = b;
    [
        aw * bx + bw * ax + ay * bz - az * by,
        aw * by + bw * ay + az * bx - ax * bz,
        aw * bz + bw * az + ax * by - ay * bx,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}
pub fn qaxis(ax: V3, a: f64) -> Q {
    let s = (0.5 * a).sin();
    [ax[0] * s, ax[1] * s, ax[2] * s, (0.5 * a).cos()]
}
pub fn qconj(q: Q) -> Q { [-q[0], -q[1], -q[2], q[3]] }
pub fn qrot(q: Q, v: V3) -> V3 {
    let qv = [q[0], q[1], q[2]];
    let t = cross(qv, v);
    let t = [t[0] + q[3] * v[0], t[1] + q[3] * v[1], t[2] + q[3] * v[2]];
    let u = cross(qv, t);
    [v[0] + 2.0 * u[0], v[1] + 2.0 * u[1], v[2] + 2.0 * u[2]]
}
pub fn qnorm(q: Q) -> Q {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n > 1e-12 { [q[0] / n, q[1] / n, q[2] / n, q[3] / n] } else { [0.0, 0.0, 0.0, 1.0] }
}

const WORLD_UP: V3 = [0.0, 1.0, 0.0];

pub fn view_basis(view: V3) -> (V3, V3) {
    let v = unit(view);
    let rf = if v[1].abs() < 0.995 { WORLD_UP } else { [0.0, 0.0, 1.0] };
    let mut right = cross(rf, v);
    if norm(right) < 1e-9 {
        right = cross([1.0, 0.0, 0.0], v);
    }
    let right = unit(right);
    (right, cross(v, right))
}

fn quat_from_basis(x: V3, y: V3, z: V3) -> Q {
    let (m00, m01, m02) = (x[0], y[0], z[0]);
    let (m10, m11, m12) = (x[1], y[1], z[1]);
    let (m20, m21, m22) = (x[2], y[2], z[2]);
    let tr = m00 + m11 + m22;
    if tr > 0.0 {
        let k = 0.5 / (tr + 1.0).sqrt();
        return qnorm([(m21 - m12) * k, (m02 - m20) * k, (m10 - m01) * k, 0.25 / k]);
    }
    if m00 > m11 && m00 > m22 {
        let k = 2.0 * (1.0 + m00 - m11 - m22).sqrt();
        return qnorm([0.25 * k, (m01 + m10) / k, (m02 + m20) / k, (m21 - m12) / k]);
    }
    if m11 > m22 {
        let k = 2.0 * (1.0 + m11 - m00 - m22).sqrt();
        return qnorm([(m01 + m10) / k, 0.25 * k, (m12 + m21) / k, (m02 - m20) / k]);
    }
    let k = 2.0 * (1.0 + m22 - m00 - m11).sqrt();
    qnorm([(m02 + m20) / k, (m12 + m21) / k, 0.25 * k, (m10 - m01) / k])
}

pub fn look_at_quat(view_dir: V3, roll: f64) -> Q {
    let v = unit(view_dir);
    let (right, up) = view_basis(v);
    let q = qmul(qaxis(v, roll), quat_from_basis(right, up, v));
    qnorm(qconj(q))
}

pub fn cam_pos(q: Q, d: f64) -> V3 { qrot(qconj(q), [0.0, 0.0, -d]) }
pub fn cam_view(q: Q) -> V3 { qrot(qconj(q), [0.0, 0.0, 1.0]) }

pub fn slerp_dir(a: V3, b: V3, u: f64) -> V3 {
    let c = dot(a, b).clamp(-1.0, 1.0);
    if c > 0.9995 {
        return unit(lerp3(a, b, u));
    }
    if c < -0.9995 {
        let axis = unit(cross(a, if a[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] }));
        let mid = cross(axis, a);
        return if u < 0.5 { slerp_dir(a, mid, 2.0 * u) } else { slerp_dir(mid, b, 2.0 * u - 1.0) };
    }
    let th = c.acos();
    let (sa, sb) = (((1.0 - u) * th).sin() / th.sin(), (u * th).sin() / th.sin());
    unit([a[0] * sa + b[0] * sb, a[1] * sa + b[1] * sb, a[2] * sa + b[2] * sb])
}
