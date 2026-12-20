# Student 2 data-quality report (calibrator fit/dev only)

- Rows: 80000 (expected 80,000); unique keys checked on load.
- Splits: {'calibrator_fit': 64000, 'calibrator_dev': 16000}
- Source images: 5000; test IDs present: 0
- Quality features finite: True; dtype float32
- Quality CPU cost: 0.24594 ms/image (vectorised NumPy)
- Labels/split/family of quality rows aligned to image rows by key (not row order).

## Rows per corruption type

| corruption_types   |   calibrator_dev |   calibrator_fit |
|:-------------------|-----------------:|-----------------:|
| brightness         |             1000 |             4000 |
| clean              |             1000 |             4000 |
| contrast           |             1000 |             4000 |
| defocus_blur       |             1000 |             4000 |
| elastic_transform  |             1000 |             4000 |
| fog                |             1000 |             4000 |
| frost              |             1000 |             4000 |
| gaussian_noise     |             1000 |             4000 |
| glass_blur         |             1000 |             4000 |
| impulse_noise      |             1000 |             4000 |
| jpeg_compression   |             1000 |             4000 |
| motion_blur        |             1000 |             4000 |
| pixelate           |             1000 |             4000 |
| shot_noise         |             1000 |             4000 |
| snow               |             1000 |             4000 |
| zoom_blur          |             1000 |             4000 |

## Corrupted rows per severity

|   severities |   calibrator_dev |   calibrator_fit |
|-------------:|-----------------:|-----------------:|
|            1 |             3000 |            12000 |
|            2 |             3000 |            12000 |
|            3 |             3000 |            12000 |
|            4 |             3000 |            12000 |
|            5 |             3000 |            12000 |

## Feature mean ± std by family

| families   |   ('brightness', 'mean') |   ('brightness', 'std') |   ('contrast', 'mean') |   ('contrast', 'std') |   ('sharpness', 'mean') |   ('sharpness', 'std') |   ('noise', 'mean') |   ('noise', 'std') |   ('clipping', 'mean') |   ('clipping', 'std') |   ('blockiness', 'mean') |   ('blockiness', 'std') |
|:-----------|-------------------------:|------------------------:|-----------------------:|----------------------:|------------------------:|-----------------------:|--------------------:|-------------------:|-----------------------:|----------------------:|-------------------------:|------------------------:|
| blur       |                   0.4805 |                  0.1218 |                 0.1845 |                0.0596 |                 -4.295  |                 1.1433 |              0.0048 |             0.0046 |                 0.0218 |                0.0736 |                   0.0027 |                  0.0089 |
| clean      |                   0.4831 |                  0.1222 |                 0.1964 |                0.06   |                 -3.5466 |                 0.6003 |              0.0086 |             0.006  |                 0.0287 |                0.0847 |                   0.0026 |                  0.0114 |
| digital    |                   0.4821 |                  0.1223 |                 0.164  |                0.0741 |                 -4.2349 |                 1.1473 |              0.0066 |             0.0057 |                 0.0193 |                0.068  |                   0.0043 |                  0.0178 |
| noise      |                   0.4815 |                  0.1195 |                 0.2012 |                0.0558 |                 -2.5195 |                 0.534  |              0.0234 |             0.0116 |                 0.0235 |                0.0611 |                   0.002  |                  0.0109 |
| weather    |                   0.5823 |                  0.135  |                 0.1752 |                0.0562 |                 -3.6396 |                 0.8424 |              0.0105 |             0.0076 |                 0.0573 |                0.1198 |                   0.0024 |                  0.0102 |

Quality features describe degradations; they are not ground-truth correctness signals.