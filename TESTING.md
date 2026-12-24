# Tests

Run the suites in separate processes from the repository root:

```bash
python -m pytest tests -q
python -m pytest revision_2026-10/execution/s1/test_core.py -q
python -m pytest revision_2026-10/execution/s2/test_s2.py -q
python -m pytest revision_2026-10/eav_detr_codrone/tests -q
python -m pytest revision_2026-10/execution/s5-bootstrap revision_2026-10/execution/s5 -q
```

All suites run on a CPU. The DIOR polygon test needs OpenCV, and the S4 tests need pytest 9.1 or a
plugin for subtests.

## Results for version 0.3.0

| Suite | Result |
| --- | --- |
| `tests` | 350 passed, 2 expected failures (angle-residual baselines on squares) |
| `execution/s1/test_core.py` | 7 passed |
| `execution/s2/test_s2.py` | 14 passed |
| `eav_detr_codrone/tests` | 60 passed |
| `execution/s3/v3/{test_s3.py,test_v2.py}` | 16 passed with the external inputs below |
| S4/v3, S5-bootstrap and S5 | 88 passed with the external inputs below, 1,185 subtests |

The runs used Python 3.13.5 and one thread for OpenMP, BLAS and MKL. Root, S1, S2 and EAV: NumPy 2.2.6,
SciPy 1.16.3, Shapely 2.1.2, pytest 8.4.2, OpenCV 4.13.0. S3, S4 and S5: NumPy 2.5.1, SciPy 1.18.0,
pytest 9.1.1.

## External inputs

| Variable | Input | Used by |
| --- | --- | --- |
| `ROTCERT_EAV_GEOMETRY` | `tools/geometry_utils.py` of EAV-DETR | S3 reference comparison |
| `ROTCERT_S3_CELLS` | original `cells.json` with its cache files | S3 identity and random-number test |
| `ROTCERT_S4_RECORDS_ROOT` | root of the prepared records with `cpu-runtime-binding-v1/code/execution/s4/v2/runs/real-input-pilot-v2-budgeted` and `LOCAL-STATUS-20260929T120155Z/FIRST-FAILURE-SCALAR-REPRODUCTION.json` | two S4 tests |

Three S3 tests and two S4 tests need these inputs; the other tests run without them.
