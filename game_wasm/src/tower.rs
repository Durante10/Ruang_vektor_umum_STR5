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
pub fn eigenvalues_2x2(_a: Mat2) -> Option<(f64, f64)> {
    todo!("Hitung trace dan determinan, lalu selesaikan persamaan kuadratnya.")
}

/// MINGGU 14: Satu vektor basis ruang eigen untuk `lambda`, yaitu penyelesaian
/// tak nol dari `(A - lambda I) x = 0`.
///
/// Kembalikan `None` jika `lambda` bukan nilai eigen dari A.
/// Kelipatan skalar tak nol dari vektor eigen juga merupakan jawaban yang benar.
pub fn eigenspace_basis_2x2(_a: Mat2, _lambda: f64) -> Option<[f64; 2]> {
    todo!("Bentuk A - lambda I, lalu cari satu penyelesaian tak nol.")
}

/// MINGGU 14: Periksa apakah `v` bukan nol adalah vektor eigen untuk `lambda`.
///
/// Syaratnya `||v|| > EPS` dan `||A v - lambda v|| <= tol * ||v||`.
/// Di atas ambang norma tersebut, toleransi residu bersifat relatif terhadap
/// skala vektor. Kembalikan `false` jika ada masukan yang tidak berhingga
/// atau jika `tol < 0`.
pub fn verify_eigenvector(_a: Mat2, _lambda: f64, _v: [f64; 2], _tol: f64) -> bool {
    todo!("Periksa ||A v - lambda v|| relatif terhadap ||v||.")
}

#[cfg(test)]
mod tests;
