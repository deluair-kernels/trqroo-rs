//! Sandwich covariance choices for the two border-price regressors.
use crate::passthrough::remap_groups;
use crate::TrqrooError::{self, InvalidInput, SingularSystem};

/// Inference on the weighted, within-transformed border design.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Inference {
    /// HC1, one-way CRV1 or two-way CGM according to supplied clusters.
    Auto,
    /// Eicker–Huber–White without a degrees-of-freedom multiplier.
    Hc0,
    /// Degrees-of-freedom adjusted HC0.
    Hc1,
    /// Divide squared residuals by one minus leverage.
    Hc2,
    /// Leave-one-out residual adjustment.
    Hc3,
    /// One-way small-sample adjusted cluster sandwich.
    Crv1,
    /// One-way inverse square root cluster leverage correction.
    Crv2,
    /// One-way delete-cluster adjustment about the full estimate.
    Crv3,
    /// Bartlett HAC with this many lags in input order.
    Hac(usize),
    /// Rademacher score bootstrap, by cluster if supplied.
    Wild {
        /// Replicate count.
        draws: usize,
        /// Deterministic generator seed.
        seed: u64,
    },
}

fn outer(m: &mut [f64; 4], a: [f64; 2], b: [f64; 2], weight: f64) {
    for i in 0..2 {
        for j in 0..2 {
            m[2 * i + j] += weight * a[i] * b[j];
        }
    }
}

// Push the residual-space correction through X_g' into score space.
// X_g' (I-H_gg)^(-p) = (I-X_g' X_g B)^(-p) X_g' for whitened X.
fn adjust(
    score: [f64; 2],
    g: [f64; 4],
    bread: &[f64],
    square_root: bool,
) -> Result<[f64; 2], TrqrooError> {
    let mut a = 1.0 - g[0] * bread[0] - g[1] * bread[2];
    let b = -g[0] * bread[1] - g[1] * bread[3];
    let c = -g[2] * bread[0] - g[3] * bread[2];
    let mut d = 1.0 - g[2] * bread[1] - g[3] * bread[3];
    let det = a * d - b * c;
    if det <= 1e-13 || a + d <= 0.0 {
        return Err(SingularSystem(
            "cluster deletion loses identification".into(),
        ));
    }
    let scale = if square_root {
        let root = det.sqrt();
        a += root;
        d += root;
        (a + d).sqrt()
    } else {
        1.0
    };
    let f = scale / (a * d - b * c);
    Ok([
        f * (d * score[0] - b * score[1]),
        f * (a * score[1] - c * score[0]),
    ])
}

pub(crate) fn covariance(
    method: Inference,
    x: &[Vec<f64>],
    res: &[f64],
    bread: &[f64],
    w: Option<&[f64]>,
    clusters: Option<&[usize]>,
) -> Result<(Vec<f64>, Vec<f64>), TrqrooError> {
    let n = res.len();
    let mut m = [0.0; 4];
    let weight = |i: usize| w.map_or(1.0, |v| v[i]);
    let score = |i: usize| [x[0][i] * res[i] * weight(i), x[1][i] * res[i] * weight(i)];
    match method {
        Inference::Hc0 | Inference::Hc2 | Inference::Hc3 => {
            for (i, (&a, &b)) in x[0].iter().zip(&x[1]).enumerate() {
                let h = weight(i)
                    * (a * (a * bread[0] + b * bread[1]) + b * (a * bread[2] + b * bread[3]));
                if method != Inference::Hc0 && h >= 1.0 - 1e-13 {
                    return Err(SingularSystem(format!("unit leverage at row {i}")));
                }
                let scale = match method {
                    Inference::Hc2 => 1.0 / (1.0 - h),
                    Inference::Hc3 => 1.0 / (1.0 - h).powi(2),
                    _ => 1.0,
                };
                outer(&mut m, score(i), score(i), scale);
            }
        }
        Inference::Hac(lags) => {
            if lags >= n {
                return Err(InvalidInput(
                    "HAC lag must be smaller than sample size".into(),
                ));
            }
            for i in 0..n {
                let a = score(i);
                outer(&mut m, a, a, 1.0);
                for lag in 1..=lags.min(i) {
                    let b = score(i - lag);
                    let kernel = 1.0 - lag as f64 / (lags + 1) as f64;
                    outer(&mut m, a, b, kernel);
                    outer(&mut m, b, a, kernel);
                }
            }
        }
        Inference::Crv2 | Inference::Crv3 | Inference::Wild { .. } => {
            let (groups, count) = match clusters {
                Some(ids) => remap_groups(ids),
                None if matches!(method, Inference::Wild { .. }) => ((0..n).collect(), n),
                None => return Err(InvalidInput("cluster_1 required".into())),
            };
            if count < 2 {
                return Err(InvalidInput("need at least two clusters".into()));
            }
            let mut scores = vec![[0.0; 2]; count];
            let mut cross = vec![[0.0; 4]; count];
            for (i, &g) in groups.iter().enumerate() {
                let a = [x[0][i], x[1][i]];
                outer(&mut cross[g], a, a, weight(i));
                let s = score(i);
                scores[g][0] += s[0];
                scores[g][1] += s[1];
            }
            if let Inference::Wild { draws, mut seed } = method {
                if draws < 2 {
                    return Err(InvalidInput("need at least two bootstrap draws".into()));
                }
                let mut mean = [0.0; 2];
                for rep in 1..=draws {
                    let mut draw = [0.0; 2];
                    for s in &scores {
                        seed = seed
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        let sign = if seed >> 63 == 0 { 1.0 } else { -1.0 };
                        draw[0] += sign * s[0];
                        draw[1] += sign * s[1];
                    }
                    let diff = [draw[0] - mean[0], draw[1] - mean[1]];
                    mean[0] += diff[0] / rep as f64;
                    mean[1] += diff[1] / rep as f64;
                    outer(
                        &mut m,
                        diff,
                        diff,
                        ((rep - 1) as f64 / rep as f64) / (draws - 1) as f64,
                    );
                }
            } else {
                let cr2 = method == Inference::Crv2;
                for (s, g) in scores.into_iter().zip(cross) {
                    let a = adjust(s, g, bread, cr2)?;
                    outer(
                        &mut m,
                        a,
                        a,
                        if cr2 {
                            1.0
                        } else {
                            (count - 1) as f64 / count as f64
                        },
                    );
                }
            }
        }
        _ => return Err(InvalidInput("unsupported covariance selection".into())),
    }
    let mut v = vec![0.0; 4];
    for i in 0..2 {
        for j in 0..2 {
            for a in 0..2 {
                for b in 0..2 {
                    v[i * 2 + j] += bread[i * 2 + a] * m[a * 2 + b] * bread[j * 2 + b];
                }
            }
        }
    }
    if v.iter().any(|x| !x.is_finite()) || v[0] < 0.0 || v[3] < 0.0 {
        return Err(SingularSystem("invalid covariance".into()));
    }
    let se = vec![v[0].sqrt(), v[3].sqrt()];
    Ok((v, se))
}
