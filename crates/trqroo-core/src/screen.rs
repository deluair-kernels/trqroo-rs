//! Small-country, single-origin TRQ shocks in a calibrated Armington market.
//! The substitution elasticity is two and composite demand elasticity is -1.
//! Other suppliers keep their baseline prices. Units are normalized so that
//! one baseline quantity unit costs one currency unit before duties.

use crate::TrqrooError;

/// Independent scenarios stored by variable for repeated evaluations.
#[derive(Default)]
pub struct QuotaScreen {
    value: Vec<f64>,
    share: Vec<f64>,
    power: Vec<f64>,
    cap: Vec<f64>,
    upper: Vec<f64>,
}

/// Price ratio, quantity, other suppliers' expenditure change, gross rent,
/// change in customs receipts and quasi-linear consumer surplus change.
pub type Impact = [f64; 6];

impl QuotaScreen {
    /// Append a positive flow and its market total (including baseline duties).
    /// The quota is relative to baseline volume. The over-duty is an additive
    /// rate above the baseline tariff, which remains the in-quota rate.
    pub fn push(
        &mut self,
        value: f64,
        market: f64,
        power: f64,
        quota_share: f64,
        over_duty: f64,
    ) -> Result<(), TrqrooError> {
        let share = value * power / market;
        let upper = 1.0 + over_duty / power;
        if [value, market, power, quota_share, upper, share]
            .iter()
            .any(|x| !x.is_finite() || *x <= 0.0)
            || share > 1.0
            || power < 1.0
            || over_duty < 0.0
            || quota_share.recip() > f64::MAX / 4.0
        {
            return Err(TrqrooError::InvalidInput(
                "invalid flow, market, tariff or quota".into(),
            ));
        }
        self.value.push(value);
        self.share.push(share);
        self.power.push(power);
        self.cap.push(quota_share);
        self.upper.push(upper);
        Ok(())
    }

    /// Solve all three regimes without a per-row root search. Reuse the
    /// caller's output capacity across runs.
    pub fn evaluate(&self, out: &mut Vec<Impact>) {
        out.resize(self.value.len(), [0.0; 6]);
        self.block(0, out);
    }

    /// Scoped workers write disjoint contiguous ranges in original row order.
    pub fn evaluate_parallel(&self, out: &mut Vec<Impact>, threads: usize) {
        if threads <= 1 || self.value.len() < 8192 {
            return self.evaluate(out);
        }
        out.resize(self.value.len(), [0.0; 6]);
        let chunk = out.len().div_ceil(threads.min(64));
        std::thread::scope(|scope| {
            let (first, rest) = out.split_at_mut(chunk);
            for (i, rows) in rest.chunks_mut(chunk).enumerate() {
                scope.spawn(move || self.block((i + 1) * chunk, rows));
            }
            self.block(0, first);
        });
    }

    fn block(&self, offset: usize, out: &mut [Impact]) {
        for (block, rows) in out.chunks_mut(512).enumerate() {
            let start = offset + block * 512;
            let range = start..start + rows.len();
            let v = &self.value[range.clone()];
            let s = &self.share[range.clone()];
            let t = &self.power[range.clone()];
            let c = &self.cap[range.clone()];
            let u = &self.upper[range];
            // A tariff ladder has a common unconstrained quota price
            // whenever the share and quota ratio are unchanged.
            let mut start = 0;
            while start < rows.len() {
                let (share, cap, value, tax) = (s[start], c[start], v[start], t[start]);
                let mut end = start + 1;
                while end < rows.len()
                    && c[end] == cap
                    && s[end] == share
                    && v[end] == value
                    && t[end] == tax
                {
                    end += 1;
                }
                if cap >= 1.0 {
                    rows[start..end].fill([1.0, value, 0.0, 0.0, 0.0, 0.0]);
                    start = end;
                    continue;
                }
                let inv = 1.0 / cap;
                let cutoff =
                    2.0 * inv / (share + (share * share + 4.0 * (1.0 - share) * inv).sqrt());
                let limit = value * cap;
                let spend = value * tax;
                let market = spend / share;
                let rest = spend * (1.0 - share);
                let impact = |r: f64, binding: bool| {
                    let inv_r = 1.0 / r;
                    let delta = (r - 1.0) * inv_r;
                    let discount = share * delta;
                    let index = 1.0 / (1.0 - discount);
                    let q = if binding {
                        limit
                    } else {
                        value * index * inv_r * inv_r
                    };
                    let rent = limit * tax * (r - 1.0);
                    let revenue = (tax - 1.0) * (q - value) + tax * (r - 1.0) * (q - limit);
                    [
                        r,
                        q,
                        rest * delta * index,
                        rent,
                        revenue,
                        market * log_price_discount(discount),
                    ]
                };
                // Tariffs at or above the binding price have identical outcomes.
                // Scan the suffix so unordered inputs still work without sorting.
                let mut split = end;
                while split > start && u[split - 1] >= cutoff {
                    split -= 1;
                }
                if split < end {
                    rows[split..end].fill(impact(cutoff, true));
                }
                for (row, &upper) in rows[start..split].iter_mut().zip(&u[start..split]) {
                    *row = impact(upper.min(cutoff), upper >= cutoff);
                }
                start = end;
            }
        }
    }
}

// log(1-d) = -2 atanh(d/(2-d)). For |z| <= 1/16 the relative
// truncation error through z^13 is at most z^14 / (15 (1-z^2)).
#[inline]
fn log_price_discount(d: f64) -> f64 {
    if d > 2.0 / 17.0 {
        return (-d).ln_1p();
    }
    let z = d / (2.0 - d);
    let x = z * z;
    let a = x * x;
    let p1 = x.mul_add(1.0 / 3.0, 1.0);
    let p2 = x.mul_add(1.0 / 7.0, 1.0 / 5.0);
    let p3 = x.mul_add(1.0 / 11.0, 1.0 / 9.0);
    -2.0 * z * a.mul_add(a.mul_add(a.mul_add(1.0 / 13.0, p3), p2), p1)
}
