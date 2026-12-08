# School-Level Determinants of Middle-to-Secondary Transition Loss Across All 38 Districts of Bihar (UDISE+ 2025–26)

**Authors:** Prashant Kumar Jha, Neha Raj  
**Working Paper:** SSRN Abstract ID `7771058`

## Overview
This repository contains the district-level aggregated dataset, statistical modeling scripts, and visualization code accompanying our empirical study on Class 8-to-9 transition attrition across all 38 districts of Bihar using UDISE+ (2025–26) data.

## Repository Structure
- `data/bihar_38_districts_udise_2025_26.csv` — District-level school infrastructure, teacher adequacy, and enrolment indicators compiled from public UDISE+ reports.
- `notebooks/` — Jupyter notebooks implementing Standardized Linear Regression, Leave-One-Out Cross-Validation (LOOCV), and Random Forest feature importance analysis.
- `figures/` — Publication-ready charts and district spatial maps.
- `requirements.txt` — Python dependencies required to reproduce the analysis.

## Key Determinants Evaluated
1. Secondary-to-upper-primary school ratio (institutional continuity)
2. Composite school share (Classes 6–10 integrated campuses)
3. Secondary Pupil–Teacher Ratio (PTR) and subject-teacher availability
4. Student–Classroom Ratio (SCR)
5. Functional girls' sanitation, electricity, ICT, and basic amenities

## Reproducibility
```bash
pip install -r requirements.txt
