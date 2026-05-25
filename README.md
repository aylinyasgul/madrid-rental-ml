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

- Features selected via RFECV with cross-validation
- Backward elimination applied with statsmodels OLS
- Model evaluated on a held-out validation set
- Key predictors: area (m²), floor, district, number of bedrooms
