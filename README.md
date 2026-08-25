# Madrid Rental Market — ML Segmentation & Price Prediction

End-to-end machine learning pipeline analysing the Madrid residential rental market. The project runs in two phases: unsupervised segmentation of the market into distinct renter profiles, followed by a linear regression model to predict rental prices within a target segment.

## Business Questions

| Phase | Question | Technique |
|---|---|---|
| 1 | How can the Madrid rental market be segmented into meaningful renter profiles? | K-Means Clustering |
| 2 | Can we accurately predict rental prices for premium spacious properties? | OLS Linear Regression |

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3 |
| Data manipulation | Pandas, NumPy |
| Machine learning | scikit-learn (K-Means, RFE, cross-validation) |
| Regression & inference | statsmodels (OLS) |
| Visualisation | Matplotlib, Seaborn |
| Notebook | Jupyter |

## Dataset

Scraped listing data for residential rentals in Madrid (`Houses for rent in Madrid.xlsx`), included in this repo.

| Property | Value |
|---|---|
| Source | Madrid rental listings |
| Key features | Rent (€/month), Area (m²), Bedrooms, Floor, District, Elevator, Exterior |

## Project Structure

```
ML_Project.ipynb                  # Complete pipeline (Phase 1 + Phase 2)
Houses for rent in Madrid.xlsx    # Raw source data
madrid_rentals_clustered.csv      # Output of Phase 1 — data with cluster labels
segment_premium_spacious.csv      # Cluster 2 segment (Premium Spacious Properties)
segment_standard_modern.csv       # Cluster 1 segment (Standard Modern Flats)
```

## How to Run

### Prerequisites

```bash
pip install pandas numpy scikit-learn statsmodels matplotlib seaborn openpyxl jupyter
```

### Run the notebook

```bash
jupyter notebook ML_Project.ipynb
```

Run all cells in order. The notebook is fully self-contained — Phase 2 reads from the CSVs exported at the end of Phase 1.

## Results

### Phase 1 — K-Means Segmentation (k = 4, Silhouette ≈ 0.39)

| Cluster | Label | Avg Rent | Avg Size | Key Trait |
|---|---|---|---|---|
| 0 | Budget Accessible Flats | ~€997/mo | ~68 m² | No elevator, older stock |
| 1 | Standard Modern Flats | ~€1,396/mo | ~78 m² | Elevator, mid-range, largest segment |
| 2 | Premium Spacious Properties | ~€2,489/mo | ~173 m² | Large, high-end districts |
| 3 | Interior High-Floor Flats | — | — | High floor, no exterior facing |

### Phase 2 — Linear Regression (Cluster 2: Premium Spacious)

Features were selected with RFECV, then reduced further by backward elimination on p-values
(`Duplex` removed at p = 0.123, `Penthouse` at p = 0.086).

**Final OLS model** — 388 observations:

| Metric | Value |
|---|:---:|
| R² | 0.732 |
| Adjusted R² | 0.726 |
| F-statistic | 129.3 (p ≈ 2.1e-103) |

**Held-out test performance:**

| Metric | Train | Test |
|---|:---:|:---:|
| MAE | €397 | €492 |
| RMSE | €544 | €679 |
| MAPE | 17.0% | 20.2% |

**Standardised coefficients** (all significant at p < 0.01). Predictors were standardised
inside the modelling pipeline, so each beta is the change in monthly rent associated with a
one-standard-deviation increase in that variable — the values are directly comparable to one
another in magnitude, but are not raw per-m² or per-district euro amounts:

| Variable | Beta (€/month per SD) |
|---|:---:|
| Size (m²) | **+732** — more than twice any other predictor |
| District: Salamanca | +344 |
| District: Chamartín | +269 |
| District: Chamberí | +205 |
| District: Retiro | +185 |
| District: Centro | +173 |
| District: Tetuán | +144 |
| District: Moncloa | +91 |

---

## Business Recommendations

1. **Price premium properties on size first, district second.** Size dominates every other
   variable in the model; district adds a meaningful but secondary premium.
2. **District premiums are steep and clearly ranked.** Salamanca carries by far the largest
   location effect, roughly four times Moncloa's — useful for both listing valuation and
   acquisition decisions, though the ranking is what transfers, not the absolute euro figure.
3. **Expect ~20% error on any individual premium listing.** The model is suitable for portfolio-
   level valuation and sanity-checking asking prices, not for pricing a single property precisely.
4. **Model each segment separately.** The segmentation step exists because one price model across
   the whole market would be dominated by the large mid-range cluster and would systematically
   misprice premium stock.

---

## Limitations

- **Advertised asking prices, not transacted rents** — listings data overstates what tenants
  actually pay.
- **R² = 0.73 with 20% test MAPE** means roughly a quarter of price variation is unexplained.
  Condition, renovation quality, exact street, and building age are not in the data.
- **A single cross-sectional snapshot** — no time dimension, so the model cannot capture market
  movement.
- **The Phase 2 model applies only to the premium spacious segment** (388 listings); it should
  not be applied to the rest of the market.
- **K-Means silhouette of 0.39** indicates moderate, not sharp, cluster separation — the segments
  are a useful simplification rather than natural groupings.
