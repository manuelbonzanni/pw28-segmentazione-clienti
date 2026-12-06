"""Produce in results/ metriche aggiuntive non calcolate da evaluate.py.

Eseguire dalla radice del repository:
    python src/metriche_aggiuntive.py

Output (tutti deterministici, seme 42):
    results/silhouette_per_cliente.csv   silhouette individuale di ogni cliente (k = 4, K-Means)
    results/silhouette_riepilogo.csv     media per segmento, numero di silhouette negative
    results/test_chi_quadrato.csv        test chi quadrato segmento x zona / categoria / piano
    results/confronto_partizioni_k3.csv  numerosità dei gruppi a k = 3 per i tre algoritmi e ARI fra le partizioni
    results/k5_occasionali.csv           profilo dei cinque gruppi a k = 5 (scomposizione del gruppo occasionali)
    results/rfm_senza_anzianita.csv      clienti nuovi (anzianità <= 30 gg) per gruppo, solo variabili RFM
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.metrics import silhouette_samples

import config as C
import segmentation as S


def load_clean():
    df, _ = S.clean_data(S.load_data())
    return df


def silhouette_outputs(df, X, seg):
    """Silhouette per cliente (k = 4) e riepilogo per segmento."""
    sil = silhouette_samples(X, seg.labels)
    out = pd.DataFrame({
        "customer_id": df["customer_id"].to_numpy(),
        "segmento": pd.Series(seg.labels).map(seg.names).to_numpy(),
        "silhouette": np.round(sil, 4),
    })
    out.to_csv(C.RESULTS_DIR / "silhouette_per_cliente.csv", index=False)

    rows = []
    for name, g in out.groupby("segmento"):
        rows.append({"segmento": name, "clienti": len(g),
                     "silhouette_media": round(g["silhouette"].mean(), 2),
                     "silhouette_negative": int((g["silhouette"] < 0).sum())})
    rows.append({"segmento": "TOTALE", "clienti": len(out),
                 "silhouette_media": round(out["silhouette"].mean(), 3),
                 "silhouette_negative": int((out["silhouette"] < 0).sum())})
    summary = pd.DataFrame(rows)
    summary.to_csv(C.RESULTS_DIR / "silhouette_riepilogo.csv", index=False)
    return summary


def chi_square_outputs(df, seg):
    """Test del chi quadrato fra segmento e variabili categoriche (non usate nel clustering)."""
    d = df.copy()
    d["segmento"] = pd.Series(seg.labels).map(seg.names).to_numpy()
    rows = []
    for var in ["zona", "categoria_preferita", "piano"]:
        table = pd.crosstab(d["segmento"], d[var])
        chi2, p, dof, _ = chi2_contingency(table)
        rows.append({"variabile": var, "chi2": round(chi2, 2), "gradi_liberta": dof,
                     "p_value": float(f"{p:.3g}")})
    out = pd.DataFrame(rows)
    out.to_csv(C.RESULTS_DIR / "test_chi_quadrato.csv", index=False)
    return out


def k3_outputs(X, df, seg4):
    """Numerosità a k = 3 per i tre algoritmi, ARI fra le partizioni e composizione rispetto ai segmenti a k = 4."""
    labels = {}
    rows = []
    for algo in ["kmeans", "gmm", "agglomerative"]:
        _, lab = S.fit_labels(X, algo, 3)
        labels[algo] = lab
        sizes = pd.Series(lab).value_counts().sort_index()
        rows.append({"algoritmo": algo, "gruppo": "sizes", "clienti": " / ".join(str(s) for s in sizes.values)})
    rows.append({"algoritmo": "ARI gmm vs agglomerative", "gruppo": "", "clienti": round(ari(labels["gmm"], labels["agglomerative"]), 4)})
    rows.append({"algoritmo": "ARI kmeans vs agglomerative", "gruppo": "", "clienti": round(ari(labels["kmeans"], labels["agglomerative"]), 4)})

    # composizione della partizione Ward a k = 3 rispetto ai segmenti di k = 4
    seg4_names = pd.Series(seg4.labels).map(seg4.names).to_numpy()
    ward = pd.Series(labels["agglomerative"])
    for g, idx in ward.groupby(ward).groups.items():
        counts = pd.Series(seg4_names[list(idx)]).value_counts()
        desc = "; ".join(f"{k}: {v}" for k, v in counts.items())
        rows.append({"algoritmo": "agglomerative k=3", "gruppo": f"gruppo {g}", "clienti": f"{len(idx)} ({desc})"})

    out = pd.DataFrame(rows)
    out.to_csv(C.RESULTS_DIR / "confronto_partizioni_k3.csv", index=False)
    return out


def k5_occasionali_outputs(df, X):
    """Profilo dei cinque gruppi a k = 5: mostra come si divide il gruppo degli occasionali."""
    seg5 = S.run_segmentation(df, k=5)
    prof = seg5.profile.copy()
    prof.to_csv(C.RESULTS_DIR / "k5_occasionali.csv", index=False, float_format="%.2f")
    return prof


def rfm_senza_anzianita_outputs(df):
    """Quanti clienti nuovi (anzianità <= 30 gg) cadono in ciascun gruppo se il modello usa solo le variabili RFM.
    Verifica l'affermazione sul gruppo dei nuovi senza anzianità fra le variabili."""
    feats = C.RFM_FEATURES
    d = S.add_tenure(df)
    from sklearn.preprocessing import StandardScaler
    Z = d[feats].astype(float).copy()
    for c in C.LOG_FEATURES:
        Z[c] = np.log1p(Z[c])
    X = StandardScaler().fit_transform(Z)
    _, lab = S.fit_labels(X, "kmeans", 4)
    d["gruppo_rfm"] = lab
    d["nuovo"] = d["anzianita_giorni"] <= 30
    rows = []
    for g, sub in d.groupby("gruppo_rfm"):
        rows.append({"gruppo": g, "clienti": len(sub),
                     "di_cui_nuovi_<=30gg": int(sub["nuovo"].sum()),
                     "quota_con_anzianita_>60gg": round(float((sub["anzianita_giorni"] > 60).mean()), 3)})
    out = pd.DataFrame(rows)
    out.to_csv(C.RESULTS_DIR / "rfm_senza_anzianita.csv", index=False)
    return out


def main():
    C.RESULTS_DIR.mkdir(exist_ok=True)
    df = load_clean()
    pre = S.Preprocessor().fit(df)
    X = pre.transform(df)
    seg4 = S.run_segmentation(df, k=4)

    print("== silhouette");   print(silhouette_outputs(df, X, seg4).to_string(index=False))
    print("== chi quadrato"); print(chi_square_outputs(df, seg4).to_string(index=False))
    print("== k = 3");        print(k3_outputs(X, df, seg4).to_string(index=False))
    print("== k = 5");        print(k5_occasionali_outputs(df, X).to_string(index=False))
    print("== RFM senza anzianità"); print(rfm_senza_anzianita_outputs(df).to_string(index=False))


if __name__ == "__main__":
    main()
