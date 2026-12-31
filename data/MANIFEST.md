# OECD ICIO 2020 SAM extracts

VERIFIED on 2026-12-30 against the supplied files in `/tmp/sota-data/`. Both are byte-for-byte copies, UTF-8 CSV, header excluded from row counts. The source identified by the staging provider is the [OECD Inter-Country Input-Output tables](https://www.oecd.org/en/data/datasets/inter-country-input-output-tables.html), accounting year 2020. These are aggregated social accounting matrix extracts. COULD NOT CONFIRM the underlying release edition, aggregation crosswalk or factor split method from the supplied files. The checksums identify these exact inputs.

| File | Rows | Columns | SHA-256 |
|---|---:|---:|---|
| oecd_icio_2020_sam_bilateral.csv | 216 | 5 | cfed737c84b0fb15d48238a2fec5e2150dc99b8edbd231bad2ccc16006853e2d |
| oecd_icio_2020_sam_factors_fd.csv | 36 | 6 | 3b5733e2811e5735516a87c51a308263439dcaac72c8cf81d107a486ce683153 |

The bilateral key is origin, destination and sector. Flow and gross output units are trillions of USD. Within-region flows include supply to the same aggregate region. The factor table provides an independent aggregation check on origin-sector totals. The baseline tariff power is uniformly one, a normalization. There are no observed tariff, quota, license, currency or preferential-origin histories here. Keep scenario assumptions separate from the observed flow values.
