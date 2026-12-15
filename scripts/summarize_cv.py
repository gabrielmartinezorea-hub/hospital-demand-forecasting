"""Summary script for cross-validation results."""

import polars as pl

df = pl.read_csv("outputs/tables/metricas_cv_train_2022_2024.csv")

print("=" * 80)
print("CROSS-VALIDATION RESULTS SUMMARY (MEAN OVER 3 FOLDS, 2022-2024)")
print("=" * 80)

# Global
print("\n[1] GLOBAL PERFORMANCE (ALL 4,115 ARTICLES):")
g = df.filter((pl.col("estrato_tipo") == "global") & (pl.col("fold") == "mean")).sort("wape")
for r in g.to_dicts():
    print(f"  {r['modelo']:<22} | WAPE: {r['wape']*100:6.2f}% | MAE: {r['mae']:7.2f} | RMSE: {r['rmse']:7.2f} | Pinball(0.9): {r['pinball_0.9']:6.2f}")

# By Quadrant
print("\n[2] PERFORMANCE BY SYNTEOS-BOYLAN QUADRANT:")
quads = df.filter(pl.col("estrato_tipo") == "cuadrante_demanda")["estrato_valor"].unique().sort().to_list()
for q in quads:
    print(f"\n  --- Quadrant: {q} ---")
    sub = df.filter((pl.col("estrato_tipo") == "cuadrante_demanda") & (pl.col("estrato_valor") == q) & (pl.col("fold") == "mean")).sort("wape").head(5)
    for r in sub.to_dicts():
        print(f"    {r['modelo']:<20} | WAPE: {r['wape']*100:6.2f}% | MAE: {r['mae']:7.2f} | RMSE: {r['rmse']:7.2f}")

# By Pareto ABC
print("\n[3] PERFORMANCE BY PARETO ABC:")
for p in ["A", "B", "C"]:
    print(f"\n  --- Pareto {p} ---")
    sub = df.filter((pl.col("estrato_tipo") == "pareto_abc") & (pl.col("estrato_valor") == p) & (pl.col("fold") == "mean")).sort("wape").head(5)
    for r in sub.to_dicts():
        print(f"    {r['modelo']:<20} | WAPE: {r['wape']*100:6.2f}% | MAE: {r['mae']:7.2f} | RMSE: {r['rmse']:7.2f}")

# By Clinical Category
print("\n[4] PERFORMANCE BY CLINICAL CATEGORY:")
cats = df.filter(pl.col("estrato_tipo") == "categoria_clinica")["estrato_valor"].unique().sort().to_list()
for c in cats:
    print(f"\n  --- Category: {c} ---")
    sub = df.filter((pl.col("estrato_tipo") == "categoria_clinica") & (pl.col("estrato_valor") == c) & (pl.col("fold") == "mean")).sort("wape").head(5)
    for r in sub.to_dicts():
        print(f"    {r['modelo']:<20} | WAPE: {r['wape']*100:6.2f}% | MAE: {r['mae']:7.2f} | RMSE: {r['rmse']:7.2f}")

print("\n" + "=" * 80)
