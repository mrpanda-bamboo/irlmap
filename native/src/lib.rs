//! Native kernels of irlmap, loaded by `irlmap/native.py` through ctypes (C ABI, no Python headers).
//!
//! Every function mirrors a numpy implementation that stays in place as the fallback:
//!   irlmap_bc1          <- dds.bc1_blocks          (same algorithm in f32, ties like numpy)
//!   irlmap_project      <- roads._project          (same f64 arithmetic: identical results)
//!   irlmap_project_many <- roads._project_many     (same)
//! Pointers come from contiguous numpy arrays; lengths are passed explicitly.

mod trace;

use std::slice;
use std::thread;

pub const ABI_VERSION: u32 = 3;

#[no_mangle]
pub extern "C" fn irlmap_abi() -> u32 {
    ABI_VERSION
}

// -- BC1 / DXT1 ---------------------------------------------------------------------------------

#[inline]
fn rgb565(c: [f32; 3]) -> u32 {
    // np.clip(np.round(c), 0, 255): numpy rounds half to even
    let q = |v: f32| v.round_ties_even().clamp(0.0, 255.0) as u32;
    ((q(c[0]) >> 3) << 11) | ((q(c[1]) >> 2) << 5) | (q(c[2]) >> 3)
}

#[inline]
fn unpack565(v: u32) -> [f32; 3] {
    let r = (v >> 11) & 31;
    let g = (v >> 5) & 63;
    let b = v & 31;
    [((r << 3) | (r >> 2)) as f32, ((g << 2) | (g >> 4)) as f32, ((b << 3) | (b >> 2)) as f32]
}

fn bc1_block(px: &[[f32; 3]; 16]) -> [u8; 8] {
    let mut mean = [0f32; 3];
    for p in px {
        for i in 0..3 {
            mean[i] += p[i];
        }
    }
    for m in &mut mean {
        *m /= 16.0;
    }
    let mut d = [[0f32; 3]; 16];
    for k in 0..16 {
        for i in 0..3 {
            d[k][i] = px[k][i] - mean[i];
        }
    }
    let mut cov = [[0f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut s = 0f32;
            for k in 0..16 {
                s += d[k][i] * d[k][j];
            }
            cov[i][j] = s;
        }
    }
    let mut axis = [1f32; 3];
    for _ in 0..4 {
        // power iteration for the principal colour axis
        let mut n = [0f32; 3];
        for i in 0..3 {
            n[i] = cov[i][0] * axis[0] + cov[i][1] * axis[1] + cov[i][2] * axis[2];
        }
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-6);
        axis = [n[0] / len, n[1] / len, n[2] / len];
    }
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for k in 0..16 {
        let p = d[k][0] * axis[0] + d[k][1] * axis[1] + d[k][2] * axis[2];
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let inset = (hi - lo) / 32.0;
    let c0 = [0, 1, 2].map(|i| mean[i] + axis[i] * (hi - inset));
    let c1 = [0, 1, 2].map(|i| mean[i] + axis[i] * (lo + inset));
    let (mut q0, mut q1) = (rgb565(c0), rgb565(c1));
    if q0 < q1 {
        std::mem::swap(&mut q0, &mut q1);
    }
    let (e0, e1) = (unpack565(q0), unpack565(q1));
    let pal = [
        e0,
        e1,
        [0, 1, 2].map(|i| (2.0 * e0[i] + e1[i]) / 3.0),
        [0, 1, 2].map(|i| (e0[i] + 2.0 * e1[i]) / 3.0),
    ];
    let mut bits = 0u32;
    if q0 != q1 {
        for k in 0..16 {
            let mut best = 0usize;
            let mut bd = f32::INFINITY;
            for (j, c) in pal.iter().enumerate() {
                let dist = (px[k][0] - c[0]).powi(2) + (px[k][1] - c[1]).powi(2) + (px[k][2] - c[2]).powi(2);
                if dist < bd {
                    bd = dist;
                    best = j; // first minimum on a tie, as argmin
                }
            }
            bits |= (best as u32) << (2 * k);
        }
    }
    let mut out = [0u8; 8];
    out[0..2].copy_from_slice(&(q0 as u16).to_le_bytes());
    out[2..4].copy_from_slice(&(q1 as u16).to_le_bytes());
    out[4..8].copy_from_slice(&bits.to_le_bytes());
    out
}

fn bc1_rows(rgb: &[u8], w: usize, by0: usize, by1: usize, out: &mut [u8]) {
    let bw = w / 4;
    for by in by0..by1 {
        for bx in 0..bw {
            let mut px = [[0f32; 3]; 16];
            for y in 0..4 {
                for x in 0..4 {
                    let o = ((by * 4 + y) * w + bx * 4 + x) * 3;
                    px[y * 4 + x] = [rgb[o] as f32, rgb[o + 1] as f32, rgb[o + 2] as f32];
                }
            }
            let b = ((by - by0) * bw + bx) * 8;
            out[b..b + 8].copy_from_slice(&bc1_block(&px));
        }
    }
}

/// rgb: h*w*3 bytes (h, w multiples of 4); out: (h/4)*(w/4)*8 bytes. threads 0 = all cores.
#[no_mangle]
pub unsafe extern "C" fn irlmap_bc1(rgb: *const u8, h: usize, w: usize, out: *mut u8, threads: usize) {
    let rgb = slice::from_raw_parts(rgb, h * w * 3);
    let bh = h / 4;
    let row_bytes = (w / 4) * 8;
    let out = slice::from_raw_parts_mut(out, bh * row_bytes);
    let cores = thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let n = if threads == 0 { cores } else { threads }.min(bh.max(1)).min((h * w / 65536).max(1));
    if n <= 1 {
        bc1_rows(rgb, w, 0, bh, out);
        return;
    }
    let per = bh.div_ceil(n);
    thread::scope(|s| {
        for (k, chunk) in out.chunks_mut(per * row_bytes).enumerate() {
            let by0 = k * per;
            let by1 = (by0 + per).min(bh);
            s.spawn(move || bc1_rows(rgb, w, by0, by1, chunk));
        }
    });
}

// -- point / segment projection ------------------------------------------------------------------

#[inline]
fn project_one(px: f64, py: f64, ax: f64, ay: f64, dx: f64, dy: f64, dd: f64, sdd: f64) -> (f64, f64, f64) {
    let t = (((px - ax) * dx + (py - ay) * dy) / dd).clamp(0.0, 1.0);
    let (qx, qy) = (ax + t * dx, ay + t * dy);
    let off = ((py - qy) * dx - (px - qx) * dy) / sdd;
    (t, (px - qx).hypot(py - qy), off)
}

/// _project of n points (p: n*2) on one segment a -> b. Outputs t, dist, off (n each).
/// dd = |b - a|^2 comes from the caller (numpy's d @ d may use FMA: computed there it stays identical).
#[no_mangle]
pub unsafe extern "C" fn irlmap_project(
    p: *const f64, n: usize, ax: f64, ay: f64, bx: f64, by: f64, dd: f64,
    t: *mut f64, dist: *mut f64, off: *mut f64,
) {
    let p = slice::from_raw_parts(p, n * 2);
    let (t, dist, off) = (slice::from_raw_parts_mut(t, n), slice::from_raw_parts_mut(dist, n),
                          slice::from_raw_parts_mut(off, n));
    let (dx, dy) = (bx - ax, by - ay);
    let sdd = dd.sqrt();
    for i in 0..n {
        let (a, b, c) = project_one(p[2 * i], p[2 * i + 1], ax, ay, dx, dy, dd, sdd);
        t[i] = a;
        dist[i] = b;
        off[i] = c;
    }
}

/// _project_many: n points on s segments (a, b: s*2 each). Outputs t, dist, off as n x s row-major.
#[no_mangle]
pub unsafe extern "C" fn irlmap_project_many(
    p: *const f64, n: usize, a: *const f64, b: *const f64, dd: *const f64, s: usize,
    t: *mut f64, dist: *mut f64, off: *mut f64,
) {
    let p = slice::from_raw_parts(p, n * 2);
    let (a, b) = (slice::from_raw_parts(a, s * 2), slice::from_raw_parts(b, s * 2));
    let dd = slice::from_raw_parts(dd, s);
    let (t, dist, off) = (slice::from_raw_parts_mut(t, n * s), slice::from_raw_parts_mut(dist, n * s),
                          slice::from_raw_parts_mut(off, n * s));
    let seg: Vec<(f64, f64, f64, f64, f64, f64)> = (0..s)
        .map(|j| {
            let (ax, ay) = (a[2 * j], a[2 * j + 1]);
            let (dx, dy) = (b[2 * j] - ax, b[2 * j + 1] - ay);
            (ax, ay, dx, dy, dd[j], dd[j].sqrt())
        })
        .collect();
    for i in 0..n {
        let (px, py) = (p[2 * i], p[2 * i + 1]);
        let row = i * s;
        for (j, &(ax, ay, dx, dy, dd, sdd)) in seg.iter().enumerate() {
            let (x, y, z) = project_one(px, py, ax, ay, dx, dy, dd, sdd);
            t[row + j] = x;
            dist[row + j] = y;
            off[row + j] = z;
        }
    }
}
