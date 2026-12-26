# Provenance Tie Group Human Review Guide

## 1. What does a provenance tie group mean?
The original processed dataset (`finalyearproj/data/mtl/`) did not store barcodes (`code`) or `product_name`. When we reconstructed the 45,502 records from the raw Open Food Facts dump (`en.openfoodfacts.org.products.csv`), **69 records** matched **multiple raw barcodes** (167 candidates total) that agreed on *every* field saved in the original processed CSV (ingredients, packaging, Eco-Grade, category, Nutri-Score, and the 4 original nutrition columns).

## 2. Why can multiple products share the same ingredient description?
Food manufacturers frequently sell multiple pack sizes (e.g., *Semoule fine 500g* vs *1kg*), minor product-name variants, or private-label equivalents using the exact same single or simple ingredient list (e.g., `100% semoule de BLE dur de qualité supérieure`).

## 3. Why matching ingredients and packaging do not necessarily mean two products are identical
Even when `ingredients_text` and `packaging_en` match word-for-word, two barcodes may represent different product weights, different textures (*Semoule fine* vs *Semoule moyenne*), or different brands that happened to reuse the same generic packaging tag (e.g., `Envelope` or `Plastic`).

## 4. Why different brands and product names matter
In Phase 2, **E2 (Product name only)** and **E3 (Product name + ingredients)** use `product_name` as a model input, and **E4/E5** use the 5 secondary nutrition columns. Choosing which raw barcode represents the record determines which `product_name` and secondary nutrition values enter the dataset—though in **all 69/69 groups**, the target `environmental_score_grade` is **identical** across all candidates.

## 5. What evidence you should consider
- **Group-level summary:** `provenance_group_review.csv` (one row per group, showing all candidate barcodes, readable product names, and whether nutrition differs).
- **Full candidate details:** `provenance_candidate_review.csv` (all 167 candidates with full `ingredients_text`, `packaging_en`, nutrition values, and raw line numbers).
- **Important scope note:** You are reviewing **source-record provenance** (whether selecting the first raw occurrence `candidate_rank == 0` matching `drop_duplicates(..., keep="first")` is acceptable), **not** recalculating the official Eco-Grade.

## 6. Available human decisions (record in `provenance_human_decisions_template.csv`)
- `accept_existing_resolution`: Keep `candidate_rank == 0` (reproduces original `keep="first"` selection; target grade is identical across candidates).
- `flag_for_investigation`: Mark the group for deeper inspection (e.g., if secondary nutrition differs substantially).
- `reject_existing_resolution`: Reject `candidate_rank == 0` and specify a preferred candidate or exclusion rule in `human_notes`.
- `uncertain`: Defer decision pending further check.

*(Note: Different product names alone do **not** automatically require rejecting `candidate_rank == 0`, since `keep="first"` deterministically selected one valid product with the exact same ingredients, packaging, and Eco-Grade.)*
