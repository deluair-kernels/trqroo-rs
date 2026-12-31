//! Pure-`std` numerical linear algebra and probability distribution helpers.

use crate::TrqrooError;

/// Verify that a floating-point scalar is finite.
#[inline]
pub fn ensure_finite(value: f64, label: &str) -> Result<f64, TrqrooError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(TrqrooError::InvalidInput(format!(
            "{label} must be finite, got {value}"
        )))
    }
}

/// Solve a dense `n x n` linear system `A x = b` via Gaussian elimination with partial pivoting.
///
/// `a` is stored in row-major order with length `n * n`.
pub fn solve_linear(a: &mut [f64], b: &mut [f64], n: usize) -> Result<Vec<f64>, TrqrooError> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if a.len() != n * n || b.len() != n {
        return Err(TrqrooError::InvalidInput(format!(
            "dimension mismatch in solve_linear: n={n}, a.len={}, b.len={}",
            a.len(),
            b.len()
        )));
    }

    for k in 0..n {
        let mut pivot_row = k;
        let mut max_val = a[k * n + k].abs();
        for i in (k + 1)..n {
            let v = a[i * n + k].abs();
            if v > max_val {
                max_val = v;
                pivot_row = i;
            }
        }
        if !max_val.is_finite() || max_val < 1e-15 {
            return Err(TrqrooError::SingularSystem(format!(
                "zero or non-finite pivot at column {k} (|pivot|={max_val:.3e})"
            )));
        }
        if pivot_row != k {
            for j in k..n {
                a.swap(k * n + j, pivot_row * n + j);
            }
            b.swap(k, pivot_row);
        }
        let diag = a[k * n + k];
        for i in (k + 1)..n {
            let factor = a[i * n + k] / diag;
            if factor != 0.0 {
                a[i * n + k] = 0.0;
                for j in (k + 1)..n {
                    a[i * n + j] -= factor * a[k * n + j];
                }
                b[i] -= factor * b[k];
            }
        }
    }

    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for j in (i + 1)..n {
            sum -= a[i * n + j] * x[j];
        }
        let diag = a[i * n + i];
        if diag.abs() < 1e-15 || !diag.is_finite() {
            return Err(TrqrooError::SingularSystem(format!(
                "near-zero diagonal at row {i}"
            )));
        }
        x[i] = sum / diag;
    }
    Ok(x)
}

/// Invert a dense symmetric or general `n x n` matrix `M` using partial-pivoted Gauss-Jordan.
pub fn invert_matrix(m: &[f64], n: usize) -> Result<Vec<f64>, TrqrooError> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if m.len() != n * n {
        return Err(TrqrooError::InvalidInput(format!(
            "invert_matrix expected {} elements, got {}",
            n * n,
            m.len()
        )));
    }
    let mut aug = vec![0.0; n * 2 * n];
    for i in 0..n {
        for j in 0..n {
            aug[i * 2 * n + j] = m[i * n + j];
        }
        aug[i * 2 * n + n + i] = 1.0;
    }

    for k in 0..n {
        let mut pivot_row = k;
        let mut max_val = aug[k * 2 * n + k].abs();
        for i in (k + 1)..n {
            let v = aug[i * 2 * n + k].abs();
            if v > max_val {
                max_val = v;
                pivot_row = i;
            }
        }
        if !max_val.is_finite() || max_val < 1e-15 {
            return Err(TrqrooError::SingularSystem(format!(
                "singular matrix at column {k}"
            )));
        }
        if pivot_row != k {
            for j in 0..(2 * n) {
                aug.swap(k * 2 * n + j, pivot_row * 2 * n + j);
            }
        }
        let inv_diag = 1.0 / aug[k * 2 * n + k];
        for j in 0..(2 * n) {
            aug[k * 2 * n + j] *= inv_diag;
        }
        for i in 0..n {
            if i != k {
                let factor = aug[i * 2 * n + k];
                if factor != 0.0 {
                    for j in 0..(2 * n) {
                        aug[i * 2 * n + j] -= factor * aug[k * 2 * n + j];
                    }
                }
            }
        }
    }

    let mut inv = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            inv[i * n + j] = aug[i * 2 * n + n + j];
        }
    }
    Ok(inv)
}

/// Result of weighted least-squares QR estimation: `(beta, residuals, (X' W X)^-1)`.
pub type WlsQrOutput = (Vec<f64>, Vec<f64>, Vec<f64>);

/// Solve weighted least squares `(X' W X) beta = X' W y` via Householder QR decomposition.
///
/// `x_cols` contains `k` columns each of length `n`. Returns `(beta, residuals, xtx_inv)`.
pub fn solve_wls_qr(
    x_cols: &[Vec<f64>],
    y: &[f64],
    weights: Option<&[f64]>,
) -> Result<WlsQrOutput, TrqrooError> {
    let k = x_cols.len();
    let n = y.len();
    if k == 0 {
        return Ok((Vec::new(), y.to_vec(), Vec::new()));
    }
    if n < k {
        return Err(TrqrooError::InvalidInput(format!(
            "insufficient observations ({n}) for {k} regressors"
        )));
    }
    for (idx, col) in x_cols.iter().enumerate() {
        if col.len() != n {
            return Err(TrqrooError::InvalidInput(format!(
                "regressor column {idx} length {} != {n}",
                col.len()
            )));
        }
    }
    if let Some(w) = weights {
        if w.len() != n {
            return Err(TrqrooError::InvalidInput(format!(
                "weights length {} != {n}",
                w.len()
            )));
        }
    }

    // Build weighted A (column-major: k columns of length n) and weighted b (length n).
    let mut a_cols: Vec<Vec<f64>> = Vec::with_capacity(k);
    let mut b = Vec::with_capacity(n);
    for (i, &yi) in y.iter().enumerate() {
        let sw = match weights {
            Some(w) => {
                if w[i] < 0.0 || !w[i].is_finite() {
                    return Err(TrqrooError::InvalidInput(format!(
                        "invalid weight at row {i}: {}",
                        w[i]
                    )));
                }
                w[i].sqrt()
            }
            None => 1.0,
        };
        b.push(yi * sw);
    }
    for col in x_cols {
        let mut wcol = Vec::with_capacity(n);
        for (i, &xij) in col.iter().enumerate() {
            let sw = match weights {
                Some(w) => w[i].sqrt(),
                None => 1.0,
            };
            wcol.push(xij * sw);
        }
        a_cols.push(wcol);
    }

    // Householder QR in-place on `a_cols` and `b`.
    let mut r_mat = vec![0.0; k * k];
    for col_idx in 0..k {
        let norm_sq: f64 = a_cols[col_idx][col_idx..n].iter().map(|&v| v * v).sum();
        let norm = norm_sq.sqrt();
        if norm < 1e-14 || !norm.is_finite() {
            return Err(TrqrooError::SingularSystem(format!(
                "collinear regressor at column {col_idx} (norm={norm:.3e})"
            )));
        }
        let x0 = a_cols[col_idx][col_idx];
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let mut v = vec![0.0; n - col_idx];
        v[0] = x0 - alpha;
        v[1..(n - col_idx)].copy_from_slice(&a_cols[col_idx][(col_idx + 1)..n]);
        let v_norm_sq: f64 = v.iter().map(|&val| val * val).sum();
        if v_norm_sq > 0.0 {
            let inv_v = 2.0 / v_norm_sq;
            // Apply to remaining columns j >= col_idx
            r_mat[col_idx * k + col_idx] = alpha;
            for j in (col_idx + 1)..k {
                let mut dot = 0.0;
                for (offset, &vo) in v.iter().enumerate() {
                    dot += vo * a_cols[j][col_idx + offset];
                }
                let scale = inv_v * dot;
                for (offset, &vo) in v.iter().enumerate() {
                    a_cols[j][col_idx + offset] -= scale * vo;
                }
                r_mat[col_idx * k + j] = a_cols[j][col_idx];
            }
            // Apply to b
            let mut dot_b = 0.0;
            for (offset, &vo) in v.iter().enumerate() {
                dot_b += vo * b[col_idx + offset];
            }
            let scale_b = inv_v * dot_b;
            for (offset, &vo) in v.iter().enumerate() {
                b[col_idx + offset] -= scale_b * vo;
            }
        } else {
            r_mat[col_idx * k + col_idx] = alpha;
            for j in (col_idx + 1)..k {
                r_mat[col_idx * k + j] = a_cols[j][col_idx];
            }
        }
    }

    // Back-substitution R * beta = b[0..k]
    let mut beta = vec![0.0; k];
    for i in (0..k).rev() {
        let mut s = b[i];
        for j in (i + 1)..k {
            s -= r_mat[i * k + j] * beta[j];
        }
        let diag = r_mat[i * k + i];
        if diag.abs() < 1e-14 || !diag.is_finite() {
            return Err(TrqrooError::SingularSystem(format!(
                "rank-deficient R matrix at column {i}"
            )));
        }
        beta[i] = s / diag;
    }

    // Compute (X' W X)^-1 = (R' R)^-1 = R^-1 (R^-1)'
    let mut r_inv = vec![0.0; k * k];
    for col_j in 0..k {
        for i in (0..=col_j).rev() {
            let mut s = if i == col_j { 1.0 } else { 0.0 };
            for l in (i + 1)..=col_j {
                s -= r_mat[i * k + l] * r_inv[l * k + col_j];
            }
            r_inv[i * k + col_j] = s / r_mat[i * k + i];
        }
    }
    let mut xtx_inv = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..k {
            let mut s = 0.0;
            let start = i.max(j);
            for l in start..k {
                s += r_inv[i * k + l] * r_inv[j * k + l];
            }
            xtx_inv[i * k + j] = s;
        }
    }

    // Compute unweighted residuals y - X beta
    let mut residuals = Vec::with_capacity(n);
    for (i, &yi) in y.iter().enumerate() {
        let mut yhat = 0.0;
        for j in 0..k {
            yhat += x_cols[j][i] * beta[j];
        }
        residuals.push(yi - yhat);
    }

    Ok((beta, residuals, xtx_inv))
}

/// Standard normal probability density function `phi(x)`.
#[inline]
pub fn norm_pdf(x: f64) -> f64 {
    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
    INV_SQRT_2PI * (-0.5 * x * x).exp()
}

/// High-precision error function `erf(x)` accurate to ~1.5e-15 in pure `std`.
pub fn erf_approx(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return 1.0;
    }
    if x == f64::NEG_INFINITY {
        return -1.0;
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax < 1e-8 {
        // Taylor expansion near 0
        let x2 = x * x;
        return 2.0 / std::f64::consts::PI.sqrt()
            * x
            * (1.0 - x2 / 3.0 + x2 * x2 / 10.0 - x2 * x2 * x2 / 42.0);
    }
    if ax <= 0.5 {
        // Rational Cody approximation for |x| <= 0.5
        const A: [f64; 5] = [
            3.161_123_743_870_565_5,
            1.138_641_541_510_501_6e2,
            3.774_852_376_853_02e2,
            3.209_377_589_138_469_4e3,
            1.857_777_061_846_031_5e-1,
        ];
        const B: [f64; 4] = [
            2.360_129_095_234_412e1,
            2.440_246_379_344_441_7e2,
            1.282_616_526_077_372_3e3,
            2.844_236_833_439_171e3,
        ];
        let z = ax * ax;
        let num = (((A[4] * z + A[0]) * z + A[1]) * z + A[2]) * z + A[3];
        let den = (((z + B[0]) * z + B[1]) * z + B[2]) * z + B[3];
        return x * (num / den);
    }
    if ax < 4.0 {
        // Rational Cody approximation for erfc(x) in [0.5, 4.0]
        const C: [f64; 9] = [
            5.641_884_969_886_701e-1,
            8.883_149_794_388_375,
            6.611_919_063_714_163e1,
            2.986_351_381_974_001e2,
            8.819_522_212_417_69e2,
            1.712_047_612_634_070_6e3,
            2.051_078_377_826_071_5e3,
            1.230_339_354_797_997_2e3,
            2.153_115_354_744_038_5e-8,
        ];
        const D: [f64; 8] = [
            1.574_492_611_070_983_5e1,
            1.176_939_508_913_125e2,
            5.371_811_018_620_099e2,
            1.621_389_574_566_690_2e3,
            3.290_799_235_733_459_6e3,
            4.362_619_090_143_247e3,
            3.439_367_674_143_721_6e3,
            1.230_339_354_803_749_4e3,
        ];
        let mut num = C[8];
        for &c in &C[..8] {
            num = num * ax + c;
        }
        let mut den = 1.0;
        for &d in &D {
            den = den * ax + d;
        }
        let erfc_val = (-ax * ax).exp() * (num / den);
        return sign * (1.0 - erfc_val);
    }
    // Asymptotic continued fraction for erfc(|x| >= 4.0)
    if ax >= 27.0 {
        return sign;
    }
    const P: [f64; 6] = [
        3.053_266_349_612_323_4e-1,
        3.603_448_999_498_044_4e-1,
        1.257_817_261_112_292_5e-1,
        1.608_378_514_874_228e-2,
        6.587_491_615_298_378e-4,
        1.631_538_713_730_209_8e-2,
    ];
    const Q: [f64; 5] = [
        2.568_520_192_289_822,
        1.872_952_849_923_460_5,
        5.279_051_029_514_285e-1,
        6.051_834_131_244_132e-2,
        2.335_204_976_268_691_9e-3,
    ];
    let z = 1.0 / (ax * ax);
    let num = ((((P[5] * z + P[0]) * z + P[1]) * z + P[2]) * z + P[3]) * z + P[4];
    let den = ((((z + Q[0]) * z + Q[1]) * z + Q[2]) * z + Q[3]) * z + Q[4];
    let frac_1_sqrt_pi = 0.5 * std::f64::consts::FRAC_2_SQRT_PI;
    let erfc_val = (-ax * ax).exp() / ax * (frac_1_sqrt_pi - z * (num / den));
    sign * (1.0 - erfc_val)
}

/// Standard normal cumulative distribution function `Phi(x)`.
#[inline]
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * (1.0 + erf_approx(x * std::f64::consts::FRAC_1_SQRT_2))
}
