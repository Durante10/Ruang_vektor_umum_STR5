pub const EPS: f64 = 1e-6;

pub type Mat2 = [[f64; 2]; 2];
pub type Vec3 = [f64; 3];

/// PROGRAM 8 (Minggu 10): Periksa syarat subruang pada sampel.
///
/// `in_set` adalah aturan keanggotaan himpunan bagian dari R^3.
/// Kembalikan `true` hanya jika ketiga syarat terpenuhi pada sampel:
/// 1. vektor nol anggota himpunan,
/// 2. untuk setiap pasangan sampel yang anggota, u + v juga anggota,
/// 3. untuk setiap skalar dan sampel yang anggota, k * u juga anggota.
///
/// Sampel yang bukan anggota diabaikan. Skalar `NaN` atau ±∞ membuat hasil `false`.
/// Hasil `true` hanya berlaku untuk sampel yang diperiksa.
pub fn is_subspace_under_samples(
    in_set: impl Fn(Vec3) -> bool,
    samples: &[Vec3],
    scalars: &[f64],
) -> bool {
    // 1. Tolak jika ada skalar NaN atau ±∞
    if scalars.iter().any(|k| !k.is_finite()) {
        return false;
    }

    // 2. Syarat 1: vektor nol harus menjadi anggota himpunan
    if !in_set([0.0, 0.0, 0.0]) {
        return false;
    }

    // Abaikan sampel yang bukan anggota himpunan
    let members: Vec<Vec3> = samples
        .iter()
        .copied()
        .filter(|&v| in_set(v))
        .collect();

    // 3. Syarat 2: untuk setiap pasangan anggota u dan v, u + v juga anggota
    for &u in &members {
        for &v in &members {
            let sum = [u[0] + v[0], u[1] + v[1], u[2] + v[2]];
            if !in_set(sum) {
                return false;
            }
        }
    }

    // 4. Syarat 3: untuk setiap skalar k dan anggota u, k * u juga anggota
    for &k in scalars {
        for &u in &members {
            let scaled = [k * u[0], k * u[1], k * u[2]];
            if !in_set(scaled) {
                return false;
            }
        }
    }

    true

}

/// PROGRAM 10 (Minggu 12): Ortogonalisasi dan normalisasi Gram-Schmidt di R^3.
///
/// Kembalikan `[e1, e2, e3]` yang ortonormal dan menjangkau ruang yang sama
/// dengan vektor input, dengan `e1` sejajar `v1` dan `span(e1, e2) = span(v1, v2)`.
/// Tanda tiap vektor basis bebas.
/// Kembalikan `None` jika ada residual yang normanya <= EPS atau ada masukan
/// yang tidak berhingga.
pub fn gram_schmidt_3d(v1: Vec3, v2: Vec3, v3: Vec3) -> Option<[Vec3; 3]> {
    let is_finite_vec = |v: Vec3| v.iter().all(|x| x.is_finite());
    let dot = |a: Vec3, b: Vec3| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let norm = |a: Vec3| dot(a, a).sqrt();
    let sub_proj = |v: Vec3, e: Vec3| {
        let proj = dot(v, e);
        [v[0] - proj * e[0], v[1] - proj * e[1], v[2] - proj * e[2]]
    };
    let normalize = |v: Vec3| -> Option<Vec3> {
        let n = norm(v);
        if !n.is_finite() || n <= EPS {
            return None;
        }
        Some([v[0] / n, v[1] / n, v[2] / n])
    };

    // 1. Tolak masukan yang mengandung NaN atau ±∞
    if !is_finite_vec(v1) || !is_finite_vec(v2) || !is_finite_vec(v3) {
        return None;
    }

    // 2. Normalisasi v1 -> e1
    let e1 = normalize(v1)?;

    // 3. Proyeksi v2 terhadap e1 -> e2
    let u2 = sub_proj(v2, e1);
    let e2 = normalize(u2)?;

    // 4. Proyeksi v3 terhadap e1 lalu e2 (Modified Gram-Schmidt) -> e3
    let u3 = sub_proj(sub_proj(v3, e1), e2);
    let e3 = normalize(u3)?;

    Some([e1, e2, e3])
}

/// PROGRAM 11 (Minggu 13): Transformasi linear pada vektor, T(v) = A v.
///
/// `col0` dan `col1` adalah kolom pertama dan kedua dari A.
pub fn apply_linear_transform(col0: [f64; 2], col1: [f64; 2], v: [f64; 2]) -> [f64; 2] {
    [
        col0[0] * v[0] + col1[0] * v[1],
        col0[1] * v[0] + col1[1] * v[1],
    ]
}

/// Transformasi linear pada ruang matriks 2 x 2, T(M) = A M B.
///
/// `a`, `m`, `b` disimpan baris per baris: `a[0]` adalah baris pertama A.
/// Perkalian dari kiri (A) dan dari kanan (B) keduanya diterapkan.
pub fn apply_matrix_operator(a: Mat2, m: Mat2, b: Mat2) -> Mat2 {
    // Closure bantu untuk perkalian dua matriks 2x2 (baris x kolom)
    let mul = |x: Mat2, y: Mat2| -> Mat2 {
        [
            [
                x[0][0] * y[0][0] + x[0][1] * y[1][0],
                x[0][0] * y[0][1] + x[0][1] * y[1][1],
            ],
            [
                x[1][0] * y[0][0] + x[1][1] * y[1][0],
                x[1][0] * y[0][1] + x[1][1] * y[1][1],
            ],
        ]
    };

    let am = mul(a, m);
    mul(am, b)
}

/// MINGGU 14: Nilai eigen matriks 2 x 2 dari persamaan karakteristik.
///
/// `det(A - lambda I) = lambda^2 - tr(A) lambda + det(A) = 0`.
/// Kembalikan `Some((kecil, besar))` terurut menaik. Diskriminan dalam toleransi
/// EPS dianggap nol. Kembalikan `None` jika nilai eigen kompleks atau masukan tak hingga.
pub fn eigenvalues_2x2(a: Mat2) -> Option<(f64, f64)> {
    if a.iter().flatten().any(|x| !x.is_finite()) {
        return None;
    }

    let trace = a[0][0] + a[1][1];
    let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    let disc = trace * trace - 4.0 * det;
    if !trace.is_finite() || !det.is_finite() || !disc.is_finite() {
        return None;
    }

    // Diskriminan negatif di luar toleransi -> nilai eigen kompleks
    if disc < -EPS {
        return None;
    }

    let root = disc.max(0.0).sqrt();
    let small = (trace - root) / 2.0;
    let large = (trace + root) / 2.0;
    Some((small, large))
}

/// MINGGU 14: Satu vektor basis ruang eigen untuk `lambda`, yaitu penyelesaian
/// tak nol dari `(A - lambda I) x = 0`.
///
/// Kembalikan `None` jika `lambda` bukan nilai eigen dari A.
/// Kelipatan skalar tak nol dari vektor eigen juga merupakan jawaban yang benar.
pub fn eigenspace_basis_2x2(a: Mat2, lambda: f64) -> Option<[f64; 2]> {
    if !lambda.is_finite() || a.iter().flatten().any(|x| !x.is_finite()) {
        return None;
    }

    // B = A - lambda I
    let b = [[a[0][0] - lambda, a[0][1]], [a[1][0], a[1][1] - lambda]];

    // Penyelesaian B x = 0 tegak lurus terhadap baris B yang tidak nol.
    // Pilih baris dengan norma terbesar agar stabil secara numerik.
    let n0 = b[0][0].hypot(b[0][1]);
    let n1 = b[1][0].hypot(b[1][1]);
    let row = if n0 >= n1 { b[0] } else { b[1] };
    let n = n0.max(n1);

    let v = if n <= EPS {
        // B hampir nol: seluruh R^2 adalah ruang eigen
        [1.0, 0.0]
    } else {
        [-row[1] / n, row[0] / n]
    };

    // Jika lambda bukan nilai eigen, v tidak memenuhi A v = lambda v
    if verify_eigenvector(a, lambda, v, EPS) {
        Some(v)
    } else {
        None
    }
}


/// MINGGU 14: Periksa apakah `v` bukan nol adalah vektor eigen untuk `lambda`.
///
/// Syaratnya `||v|| > EPS` dan `||A v - lambda v|| <= tol * ||v||`.
/// Di atas ambang norma tersebut, toleransi residu bersifat relatif terhadap
/// skala vektor. Kembalikan `false` jika ada masukan yang tidak berhingga
/// atau jika `tol < 0`.
pub fn verify_eigenvector(a: Mat2, lambda: f64, v: [f64; 2], tol: f64) -> bool {
    if !lambda.is_finite()
        || !tol.is_finite()
        || tol < 0.0
        || a.iter().flatten().any(|x| !x.is_finite())
        || v.iter().any(|x| !x.is_finite())
    {
        return false;
    }

    // v bukan nol: ||v|| > EPS (hypot menghindari overflow)
    let norm_v = v[0].hypot(v[1]);
    if !(norm_v > EPS) {
        return false;
    }

    // Residu linear terhadap v, jadi hitung pada v / s (s = komponen terbesar)
    // agar tidak overflow untuk vektor yang sangat besar.
    let s = v[0].abs().max(v[1].abs());
    let u = [v[0] / s, v[1] / s];
    let r0 = a[0][0] * u[0] + a[0][1] * u[1] - lambda * u[0];
    let r1 = a[1][0] * u[0] + a[1][1] * u[1] - lambda * u[1];
    let residual = r0.hypot(r1) * s; // = ||A v - lambda v||

    residual.is_finite() && residual <= tol * norm_v
}

#[cfg(test)]
mod tests;
