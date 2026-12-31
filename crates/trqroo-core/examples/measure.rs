#![forbid(unsafe_code)]
use std::{
    env, fs,
    hint::black_box,
    io::{BufWriter, Write},
    time::Instant,
};
use trqroo_core::screen::QuotaScreen;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().collect();
    let threads = args[3].parse()?;
    let input = fs::read(&args[1])?;
    let mut book = QuotaScreen::default();
    let (rows, extra) = input.as_chunks::<40>();
    if !extra.is_empty() || rows.is_empty() {
        return Err("invalid input size".into());
    }
    for row in rows {
        let mut fields = [0.0; 5];
        for (v, bytes) in fields.iter_mut().zip(row.as_chunks::<8>().0) {
            *v = f64::from_le_bytes(*bytes);
        }
        let [v, e, t, q, d] = fields;
        book.push(v, e, t, q, d)?;
    }
    let mut out = Vec::new();
    book.evaluate_parallel(&mut out, threads);
    for _ in 0..9 {
        let start = Instant::now();
        black_box(&book).evaluate_parallel(black_box(&mut out), threads);
        black_box(&out);
        let ns = start.elapsed().as_nanos();
        println!("{ns}");
    }
    let mut writer = BufWriter::new(fs::File::create(&args[2])?);
    for row in out {
        for v in row {
            writer.write_all(&v.to_le_bytes())?;
        }
    }
    writer.flush()?;
    Ok(())
}
