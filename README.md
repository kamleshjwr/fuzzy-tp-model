# fuzzy-tp-model

Code for the paper "Choosing the Right Model under Uncertainty: A Comparison of
Classical and Fuzzy Approaches to the Transportation Problem"
(K. Kumar, A. Sharma, O. Sikhwal).

## Requirements
Python 3.9+, numpy, scipy, pandas
    pip install numpy scipy pandas

## Usage
    python fuzzy_tp_comparison.py example      # illustrative example, Section 5.1
    python fuzzy_tp_comparison.py all          # full study, Sections 5.1-5.2 (about 8 min on 2 cores)

Results (Tables 7-13, one row per instance) are written to the folder `results/`.
All random numbers use fixed seeds, so every run reproduces the same results.

## Citation
Kumar, K., Sharma, A., & Sikhwal, O. (2026). fuzzy-tp-model (Version 1.0.0)
[Computer software]. https://doi.org/10.5281/zenodo.XXXXXXX
