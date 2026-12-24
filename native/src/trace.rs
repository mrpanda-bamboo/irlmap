//! Ray casting against a whole track on all CPU cores (tools/track_sim.py, tools/render.py): checks and
//! pictures of a finished track without starting the game or using the graphics card.
//! Bounding volume hierarchy (binned SAH, built in parallel), Moeller-Trumbore, watertight enough with a
//! small tolerance on the edges. Not used by the build itself.

use std::slice;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

const LEAF: usize = 4;
const BINS: usize = 16;

#[derive(Clone, Copy)]
struct Node {
    lo: [f32; 3],
    hi: [f32; 3],
    at: u32, // leaf: first triangle; inner: index of the right child (the left one follows)
    n: u32,  // 0 = inner node
}

pub struct Bvh {
    nodes: Vec<Node>,
    tri: Vec<[f32; 9]>, // a, b - a, c - a in leaf order
    id: Vec<u32>,
    flag: Vec<u8>,
}

#[derive(Clone, Copy)]
struct Item {
    lo: [f32; 3],
    hi: [f32; 3],
    id: u32,
}

fn grow(lo: &mut [f32; 3], hi: &mut [f32; 3], a: &[f32; 3], b: &[f32; 3]) {
    for k in 0..3 {
        lo[k] = lo[k].min(a[k]);
        hi[k] = hi[k].max(b[k]);
    }
}

fn area(lo: &[f32; 3], hi: &[f32; 3]) -> f32 {
    let d = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    if d[0] < 0.0 {
        return 0.0;
    }
    d[0] * d[1] + d[1] * d[2] + d[2] * d[0]
}

const EMPTY: ([f32; 3], [f32; 3]) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);

/// Nodes of a subtree; child and triangle indices are relative to the subtree's own start.
fn build(items: &mut [Item], first: usize, depth: usize, spare: usize) -> Vec<Node> {
    let (mut lo, mut hi) = EMPTY;
    let (mut cl, mut ch) = EMPTY;
    for it in items.iter() {
        grow(&mut lo, &mut hi, &it.lo, &it.hi);
        let c = [it.lo[0] + it.hi[0], it.lo[1] + it.hi[1], it.lo[2] + it.hi[2]];
        grow(&mut cl, &mut ch, &c, &c);
    }
    let n = items.len();
    let leaf = || vec![Node { lo, hi, at: first as u32, n: n as u32 }];
    if n <= LEAF {
        return leaf();
    }
    let ax = (0..3).max_by(|&a, &b| (ch[a] - cl[a]).total_cmp(&(ch[b] - cl[b]))).unwrap();
    let w = ch[ax] - cl[ax];
    let mut mid = 0;
    if w > 0.0 && depth < 60 {
        let bin = |it: &Item| (((it.lo[ax] + it.hi[ax] - cl[ax]) / w * BINS as f32) as usize).min(BINS - 1);
        let mut b = [(EMPTY.0, EMPTY.1, 0usize); BINS];
        for it in items.iter() {
            let e = &mut b[bin(it)];
            grow(&mut e.0, &mut e.1, &it.lo, &it.hi);
            e.2 += 1;
        }
        let mut right = [0.0f32; BINS];
        let (mut l, mut h) = EMPTY;
        let mut c = 0;
        for k in (1..BINS).rev() {
            grow(&mut l, &mut h, &b[k].0, &b[k].1);
            c += b[k].2;
            right[k] = area(&l, &h) * c as f32;
        }
        let (mut l, mut h) = EMPTY;
        let mut c = 0;
        let (mut best, mut cut) = (f32::INFINITY, 0);
        for k in 1..BINS {
            grow(&mut l, &mut h, &b[k - 1].0, &b[k - 1].1);
            c += b[k - 1].2;
            let cost = area(&l, &h) * c as f32 + right[k];
            if c > 0 && c < n && cost < best {
                best = cost;
                cut = k;
            }
        }
        if cut > 0 {
            let mut i = 0;
            for j in 0..n {
                if bin(&items[j]) < cut {
                    items.swap(i, j);
                    i += 1;
                }
            }
            mid = i;
        }
    }
    if mid == 0 || mid == n {
        mid = n / 2; // (all centres in one place)
    }
    let (a, b) = items.split_at_mut(mid);
    let (l, r) = if n > 20_000 && spare > 1 {
        thread::scope(|s| {
            let t = s.spawn(move || build(b, first + mid, depth + 1, spare / 2));
            let l = build(a, first, depth + 1, spare - spare / 2);
            (l, t.join().unwrap())
        })
    } else {
        (build(a, first, depth + 1, 1), build(b, first + mid, depth + 1, 1))
    };
    let mut out = Vec::with_capacity(1 + l.len() + r.len());
    out.push(Node { lo, hi, at: 1 + l.len() as u32, n: 0 });
    out.extend(l);
    out.extend(r);
    out
}

fn cores(threads: usize) -> usize {
    if threads > 0 {
        threads
    } else {
        thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    }
}

/// tris: n * 9 floats (three corners each); flags: n bytes (see irlmap_bvh_trace). Free with irlmap_bvh_free.
#[no_mangle]
pub unsafe extern "C" fn irlmap_bvh_new(tris: *const f32, flags: *const u8, n: usize, threads: usize) -> *mut Bvh {
    let t = slice::from_raw_parts(tris, n * 9);
    let f = slice::from_raw_parts(flags, n);
    let mut items: Vec<Item> = (0..n)
        .map(|i| {
            let q = &t[i * 9..i * 9 + 9];
            let (mut lo, mut hi) = EMPTY;
            for k in 0..3 {
                let p = [q[k * 3], q[k * 3 + 1], q[k * 3 + 2]];
                grow(&mut lo, &mut hi, &p, &p);
            }
            Item { lo, hi, id: i as u32 }
        })
        .collect();
    let nodes = if n == 0 { Vec::new() } else { build(&mut items, 0, 0, cores(threads)) };
    let tri = items
        .iter()
        .map(|it| {
            let q = &t[it.id as usize * 9..it.id as usize * 9 + 9];
            [q[0], q[1], q[2], q[3] - q[0], q[4] - q[1], q[5] - q[2], q[6] - q[0], q[7] - q[1], q[8] - q[2]]
        })
        .collect();
    let flag = items.iter().map(|it| f[it.id as usize]).collect();
    Box::into_raw(Box::new(Bvh { nodes, tri, id: items.iter().map(|it| it.id).collect(), flag }))
}

#[no_mangle]
pub unsafe extern "C" fn irlmap_bvh_free(b: *mut Bvh) {
    if !b.is_null() {
        drop(Box::from_raw(b));
    }
}

fn hit(b: &Bvh, o: &[f32], d: &[f32], tmax: f32, want: u8, any: bool) -> (f32, i32, f32, f32) {
    let mut best = (tmax, -1i32, 0.0, 0.0);
    if b.nodes.is_empty() {
        return best;
    }
    let inv = [1.0 / d[0], 1.0 / d[1], 1.0 / d[2]];
    let enter = |n: &Node, far: f32| -> f32 {
        let (mut a, mut z) = (0.0f32, far);
        for k in 0..3 {
            if d[k] == 0.0 {
                if o[k] < n.lo[k] || o[k] > n.hi[k] {
                    return f32::INFINITY;
                }
                continue;
            }
            let (p, q) = ((n.lo[k] - o[k]) * inv[k], (n.hi[k] - o[k]) * inv[k]);
            a = a.max(p.min(q));
            z = z.min(p.max(q));
        }
        if a <= z * 1.000001 { a } else { f32::INFINITY }
    };
    let mut stack = [0u32; 128];
    let mut sp = 1;
    while sp > 0 {
        sp -= 1;
        let mut at = stack[sp] as usize;
        if enter(&b.nodes[at], best.0) == f32::INFINITY {
            continue;
        }
        loop {
            let n = &b.nodes[at];
            if n.n > 0 {
                for i in n.at as usize..(n.at + n.n) as usize {
                    if b.flag[i] & want == 0 {
                        continue;
                    }
                    let q = &b.tri[i];
                    let (e1, e2) = ([q[3], q[4], q[5]], [q[6], q[7], q[8]]);
                    let p = [d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]];
                    let det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2];
                    if det.abs() < 1e-12 {
                        continue;
                    }
                    let f = 1.0 / det;
                    let s = [o[0] - q[0], o[1] - q[1], o[2] - q[2]];
                    let u = f * (s[0] * p[0] + s[1] * p[1] + s[2] * p[2]);
                    if !(-1e-5..=1.00001).contains(&u) {
                        continue;
                    }
                    let c = [s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]];
                    let v = f * (d[0] * c[0] + d[1] * c[1] + d[2] * c[2]);
                    if v < -1e-5 || u + v > 1.00001 {
                        continue;
                    }
                    let t = f * (e2[0] * c[0] + e2[1] * c[1] + e2[2] * c[2]);
                    if t > 0.0 && t < best.0 {
                        best = (t, b.id[i] as i32, u, v);
                        if any {
                            return best;
                        }
                    }
                }
                break;
            }
            let (l, r) = (at + 1, at + n.at as usize);
            let (a, z) = (enter(&b.nodes[l], best.0), enter(&b.nodes[r], best.0));
            let (near, far, a, z) = if a <= z { (l, r, a, z) } else { (r, l, z, a) };
            if a == f32::INFINITY {
                break;
            }
            if z < f32::INFINITY && sp < 128 {
                stack[sp] = far as u32;
                sp += 1;
            }
            at = near;
        }
    }
    best
}

/// n rays (org, dir: n*3 floats; tmax: n floats) against the triangles whose flag shares a bit with `want`.
/// out_t: distance in units of dir (tmax: nothing hit), out_id: triangle or -1, out_uv: n*2 barycentrics.
/// any != 0: the first hit found is enough (shadows).
#[no_mangle]
pub unsafe extern "C" fn irlmap_bvh_trace(
    b: *const Bvh, org: *const f32, dir: *const f32, tmax: *const f32, n: usize, want: u8, any: u8,
    out_t: *mut f32, out_id: *mut i32, out_uv: *mut f32, threads: usize,
) {
    const CHUNK: usize = 2048;
    let b = &*b;
    let (o, d, m) = (slice::from_raw_parts(org, n * 3), slice::from_raw_parts(dir, n * 3), slice::from_raw_parts(tmax, n));
    let (pt, pi, pu) = (out_t as usize, out_id as usize, out_uv as usize);
    let next = AtomicUsize::new(0);
    let work = || loop {
        let a = next.fetch_add(CHUNK, Ordering::Relaxed);
        if a >= n {
            break;
        }
        for i in a..(a + CHUNK).min(n) {
            let h = hit(b, &o[i * 3..i * 3 + 3], &d[i * 3..i * 3 + 3], m[i], want, any != 0);
            // (every index is written by one thread only)
            unsafe {
                *(pt as *mut f32).add(i) = h.0;
                *(pi as *mut i32).add(i) = h.1;
                *(pu as *mut f32).add(i * 2) = h.2;
                *(pu as *mut f32).add(i * 2 + 1) = h.3;
            }
        }
    };
    thread::scope(|s| {
        for _ in 1..cores(threads).min(n.div_ceil(CHUNK).max(1)) {
            s.spawn(&work);
        }
        work();
    });
}
