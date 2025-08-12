# Final Presentation — Global Fashion Retail Analytics

**Team:**  
- Mandeep Singh Brar (8989367)  
- Babandeep (9001552)  
- Hasyashri Bhatt (9028501)

A complete, reproducible workflow for the Global Fashion Retail dataset: data loading → cleaning → merge → EDA → hypothesis tests → dimensionality reduction → time series → clustering/regression/classification/probabilistic modeling → conclusions and next steps. Present directly from the same notebook you submit.

---

## 1) Project Overview

**Goal.** Quantify how discount windows affect sales at the transaction level, identify meaningful segments, and surface weekly/monthly patterns for planning.  
**Final hypothesis.** *Time-bounded, category-level discounts increase transaction **volume** and **revenue** during the promotion window vs. non-discount periods.*  
**Outcome (summary).** In our run, **basket size did not increase** and **per-line revenue decreased** during discounts; clusters and models reveal clear structure and strong seasonality guides planning. We recommend **targeted** promotions and **causal** evaluation (DID) for traffic-level lift, plus margin-aware optimization.

---

## 2) Data Sources

Dataset: **Global Fashion Retail Stores** (Kaggle).  
Tables used: **transactions**, **products**, **stores**, **discounts**, **customers**.

**Joins & features**
- `transactions ⟕ products` (Product ID) ⟕ `stores` (Store ID) ⟕ `discounts` ((Category, Sub Category))
- Derived: **In_Discount_Period = (Date ≥ Start) & (Date ≤ End)**
- Filter: positive **Quantity** and **Line Total**

**Merged shape (this run):** ~ **1,328,263 rows × 42 columns**.

> **Attribution:** Data derived from the “Global Fashion Retail Stores” dataset on Kaggle (for class use).

---

## 3) Folder Structure

project-root/
├─ Data/ # transactions.csv, products.csv, stores.csv, discounts.csv, customers.csv
├─ retail_loader.py # loader/clean/merge utilities
├─ Final Presentation.ipynb # main notebook 
├─ ProblemAnalysis5.ipynb # earlier work 
└─ README.md 


---




