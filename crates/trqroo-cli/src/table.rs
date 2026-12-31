use std::collections::{BTreeMap, BTreeSet};

use trqroo_core::{json::JsonValue, screen::QuotaScreen, TrqrooError};
use TrqrooError::InvalidInput;

fn csv_error(err: csv::Error) -> TrqrooError {
    InvalidInput(err.to_string())
}

fn missing(value: &str) -> bool {
    value.is_empty()
        || ["nan", "na", "n/a", "null", "."]
            .iter()
            .any(|x| value.eq_ignore_ascii_case(x))
}

fn number(value: &str) -> Result<f64, TrqrooError> {
    value
        .parse::<f64>()
        .ok()
        .filter(|x| x.is_finite())
        .ok_or_else(|| InvalidInput(format!("invalid numeric cell '{value}'")))
}

fn columns(reader: &mut csv::Reader<&[u8]>) -> Result<Vec<String>, TrqrooError> {
    let names: Vec<_> = reader
        .headers()
        .map_err(csv_error)?
        .iter()
        .map(String::from)
        .collect();
    if names.iter().collect::<BTreeSet<_>>().len() != names.len()
        || names.iter().any(String::is_empty)
    {
        return Err(InvalidInput("empty or duplicate CSV header".into()));
    }
    Ok(names)
}

fn reader(raw: &str) -> csv::Reader<&[u8]> {
    csv::ReaderBuilder::new()
        .trim(csv::Trim::All)
        .from_reader(raw.as_bytes())
}

pub fn screen(raw: &str, quota: f64, duty: f64) -> Result<JsonValue, TrqrooError> {
    let mut reader = reader(raw);
    let names = columns(&mut reader)?;
    let mut indices = Vec::new();
    for name in [
        "origin",
        "destination",
        "sector",
        "flow_usd_tn",
        "tariff_power_t0",
    ] {
        indices.push(
            names
                .iter()
                .position(|x| x == name)
                .ok_or_else(|| InvalidInput(format!("missing {name}")))?,
        );
    }
    let mut totals = BTreeMap::new();
    let mut keys = BTreeSet::new();
    let mut rows = Vec::new();
    let mut dropped = 0;
    for record in reader.records() {
        let record = record.map_err(csv_error)?;
        let cell = |i: usize| &record[indices[i]];
        if (0..5).any(|i| missing(cell(i))) {
            dropped += 1;
            continue;
        }
        let market = (cell(1).to_owned(), cell(2).to_owned());
        if !keys.insert((market.clone(), cell(0).to_owned())) {
            return Err(InvalidInput("duplicate bilateral key".into()));
        }
        let v = number(cell(3))?;
        let power = number(cell(4))?;
        if v < 0.0 || power < 1.0 {
            return Err(InvalidInput("invalid flow or tariff power".into()));
        }
        *totals.entry(market.clone()).or_insert(0.0) += v * power;
        if cell(0) != cell(1) && v > 0.0 {
            rows.push((cell(0).to_owned(), market, v, power));
        }
    }
    if rows.is_empty() {
        return Err(InvalidInput("no positive cross-region flows".into()));
    }
    let mut book = QuotaScreen::default();
    for (_, market, v, power) in &rows {
        book.push(*v, totals[market], *power, quota, duty)?;
    }
    let mut impacts = Vec::new();
    book.evaluate(&mut impacts);
    let mut results = Vec::new();
    for ((origin, (dest, sector), v, _), impact) in rows.into_iter().zip(impacts) {
        let mut row = BTreeMap::from([
            ("origin".into(), JsonValue::String(origin)),
            ("destination".into(), JsonValue::String(dest)),
            ("sector".into(), JsonValue::String(sector)),
            ("baseline".into(), JsonValue::Number(v)),
        ]);
        for (name, value) in [
            "price_ratio",
            "quantity",
            "other_change",
            "rent",
            "revenue_change",
            "consumer_surplus_change",
        ]
        .iter()
        .zip(impact)
        {
            if !value.is_finite() {
                return Err(InvalidInput("nonfinite policy impact".into()));
            }
            row.insert((*name).into(), JsonValue::Number(value));
        }
        results.push(JsonValue::Object(row));
    }
    Ok(JsonValue::Object(BTreeMap::from([
        ("dropped_rows".into(), JsonValue::Number(dropped as f64)),
        ("scenarios".into(), JsonValue::Array(results)),
    ])))
}

pub fn panel(raw: &str) -> Result<JsonValue, TrqrooError> {
    let mut reader = reader(raw);
    let names = columns(&mut reader)?;
    let required = [
        "d_ln_cif_price",
        "d_ln_landed_price",
        "d_ln_quantity",
        "d_ln_value",
        "d_ln_tariff",
        "d_ln_fx",
    ];
    for name in required {
        if !names.iter().any(|x| x == name) {
            return Err(InvalidInput(format!("missing {name}")));
        }
    }
    let used: Vec<_> = names
        .iter()
        .enumerate()
        .filter(|(_, k)| {
            required.contains(&k.as_str())
                || matches!(
                    k.as_str(),
                    "weights" | "cluster_1" | "cluster_2" | "d_ln_tariff_iv"
                )
                || k.starts_with("fe_")
        })
        .collect();
    let mut values = vec![Vec::new(); names.len()];
    let mut labels = vec![BTreeMap::new(); names.len()];
    let mut dropped = 0;
    for record in reader.records() {
        let record = record.map_err(csv_error)?;
        if used.iter().any(|(i, _)| missing(&record[*i])) {
            dropped += 1;
            continue;
        }
        for &(i, name) in &used {
            let x = if name.starts_with("fe_") || name.starts_with("cluster_") {
                let next = labels[i].len();
                *labels[i].entry(record[i].to_owned()).or_insert(next) as f64
            } else {
                number(&record[i])?
            };
            values[i].push(JsonValue::Number(x));
        }
    }
    let mut fields = BTreeMap::new();
    let mut groups = Vec::new();
    for (i, name) in used {
        let array = JsonValue::Array(std::mem::take(&mut values[i]));
        if name.starts_with("fe_") {
            groups.push(array);
        } else {
            fields.insert(name.clone(), array);
        }
    }
    fields.insert("fe_groups".into(), JsonValue::Array(groups));
    Ok(JsonValue::Object(BTreeMap::from([
        ("panel".into(), JsonValue::Object(fields)),
        ("dropped_rows".into(), JsonValue::Number(dropped as f64)),
    ])))
}

/// Preserve alignment across every outcome, control, instrument and group.
pub fn complete_cases(mut doc: JsonValue) -> Result<JsonValue, TrqrooError> {
    let JsonValue::Object(root) = &mut doc else {
        return Err(InvalidInput("expected panel object".into()));
    };
    for key in ["panel", "domestic_panel"] {
        let Some(JsonValue::Object(panel)) = root.get_mut(key) else {
            continue;
        };
        let mut columns = Vec::new();
        for (name, value) in panel {
            if let JsonValue::Array(array) = value {
                if name == "fe_groups" {
                    for group in array {
                        let JsonValue::Array(ids) = group else {
                            return Err(InvalidInput("expected group vector".into()));
                        };
                        columns.push(ids);
                    }
                } else if name.starts_with("d_ln_")
                    || matches!(name.as_str(), "weights" | "cluster_1" | "cluster_2")
                {
                    columns.push(array);
                }
            }
        }
        let n = columns.first().map_or(0, |v| v.len());
        let mut keep = vec![true; n];
        for col in &columns {
            if col.len() != n {
                return Err(InvalidInput("unaligned panel vectors".into()));
            }
            for (ok, cell) in keep.iter_mut().zip(col.iter()) {
                if matches!(cell, JsonValue::Null)
                    || matches!(cell,JsonValue::String(v) if missing(v.trim()))
                {
                    *ok = false;
                }
            }
        }
        let dropped = keep.iter().filter(|&&k| !k).count();
        if dropped > 0 {
            for col in columns {
                let mut i = 0;
                col.retain(|_| {
                    i += 1;
                    keep[i - 1]
                });
            }
        }
        let label = if key == "panel" {
            "dropped_rows"
        } else {
            "domestic_dropped_rows"
        };
        root.insert(label.into(), JsonValue::Number(dropped as f64));
    }
    Ok(doc)
}
