# solve_3_1.py
from pathlib import Path
import csv
import joblib
import numpy as np
from scipy.signal import butter, sosfiltfilt, welch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from starter import rows, load

ROOT = Path(__file__).parent
FS = 125
OUT_DIR = ROOT / "submission_3_1"
OUT_DIR.mkdir(exist_ok=True)

# Предрасчитанные фильтры подполос (строго внутри (0, 62.5) Гц)
SUBBANDS = {
    "all": (1.5, 40.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
}
SOS = {k: butter(4, [lo, hi], btype="band", fs=FS, output="sos") for k, (lo, hi) in SUBBANDS.items()}
TRIU_0 = np.triu_indices(10, k=0)
SCALE_TRI = np.where(TRIU_0[0] == TRIU_0[1], 1.0, np.sqrt(2.0))


def log_cov_features(x: np.ndarray, shrink: float = 0.1) -> np.ndarray:
    """Нормированная по следу регуляризованная ковариация в log-Euclidean пространстве."""
    x = x.astype(np.float64)
    x = x - x.mean(axis=-1, keepdims=True)
    cov = (x @ x.T) / x.shape[-1]
    tr = np.trace(cov)
    if tr > 1e-12:
        cov = cov / tr
    cov = (1.0 - shrink) * cov + shrink * (np.eye(10) / 10.0)
    vals, vecs = np.linalg.eigh(cov)
    vals = np.clip(vals, 1e-6, None)
    log_c = (vecs * np.log(vals)) @ vecs.T
    return log_c[TRIU_0] * SCALE_TRI


def extract_window_features(x: np.ndarray):
    """Возвращает общий вектор признаков (id и state) и компактные спектральные признаки."""
    f, psd = welch(x.astype(np.float64), fs=FS, nperseg=250, axis=-1)  # шаг 0.5 Гц
    # 19 бинов шириной 2 Гц: [1,3), [3,5), ..., [37,39] + [39,40.1]
    edges = [(a, a + 2.0) for a in range(1, 39, 2)]
    bands = np.stack([psd[:, (f >= a) & (f < b)].sum(axis=-1) * 0.5 for a, b in edges], axis=-1)  # (10, 19)
    log_abs = np.log(1e-8 + bands)

    # Относительная мощность (устойчива к сдвигу импеданса между визитами 1 и 2)
    total = psd[:, (f >= 1.0) & (f <= 40.0)].sum(axis=-1, keepdims=True) * 0.5
    log_rel = np.log(1e-8 + bands / (total + 1e-8))

    # Пространственная топография внутри окна (вычитаем среднее по каналам)
    topo = log_abs - log_abs.mean(axis=0, keepdims=True)

    # Канонические полосы (delta, theta, alpha, alpha_lo, alpha_hi, beta, gamma)
    canon_edges = [(1, 4), (4, 8), (8, 13), (8, 10.5), (10.5, 13), (13, 30), (30, 40.1)]
    canon = np.stack([psd[:, (f >= a) & (f < b)].sum(axis=-1) * 0.5 for a, b in canon_edges], axis=-1)
    log_canon = np.log(1e-8 + canon)
    log_canon_rel = np.log(1e-8 + canon / (total + 1e-8))

    # Пиковая альфа-частота и затылочно-лобный градиент (важно для eyesopen/eyesclosed)
    a_mask = (f >= 7.0) & (f <= 13.5)
    f_a = f[a_mask]
    p_a = psd[:, a_mask]
    paf = (p_a * f_a[None, :]).sum(axis=-1) / (p_a.sum(axis=-1) + 1e-8)
    occ_minus_front = log_canon_rel[7:10, :].mean(axis=0) - log_canon_rel[0:3, :].mean(axis=0)

    # Log-covariance по подполосам
    cov_feats = []
    for k, sos in SOS.items():
        xb = sosfiltfilt(sos, x.astype(np.float64), axis=-1)
        cov_feats.append(log_cov_features(xb, shrink=0.1))

    feat_id = np.concatenate([
        log_rel.ravel(),
        topo.ravel(),
        log_canon.ravel() * 0.5,
        paf / 10.0,
        *cov_feats,
    ])
    feat_state = np.concatenate([
        log_canon.ravel(),
        log_canon_rel.ravel(),
        (log_canon_rel - log_canon_rel.mean(axis=0, keepdims=True)).ravel(),
        occ_minus_front,
        cov_feats[2],  # alpha log-cov
        cov_feats[3],  # beta log-cov
    ])
    return feat_id.astype(np.float64), feat_state.astype(np.float64)


def load_split_table(meta):
    ids = [r["id"] for r in meta]
    roles = np.array([r["role"] for r in meta])
    subjs = np.array([r["subject"] for r in meta])
    conds = np.array([r["condition"] for r in meta])
    X_id, X_st = [], []
    for k in ids:
        fi, fs = extract_window_features(load(k))
        X_id.append(fi)
        X_st.append(fs)
    return {
        "ids": np.array(ids),
        "roles": roles,
        "subjects": subjs,
        "conditions": conds,
        "X_id": np.vstack(X_id),
        "X_st": np.vstack(X_st),
    }


def l2_norm(A: np.ndarray) -> np.ndarray:
    return A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-12)


class IdentityTransformer:
    """StandardScaler -> PCA -> удаление оси eyesclosed-eyesopen -> WCCN-отбеливание -> L2."""

    def __init__(self, n_pca: int = 48, reg: float = 0.4, remove_state: bool = True):
        self.n_pca = n_pca
        self.reg = reg
        self.remove_state = remove_state

    def fit(self, X: np.ndarray, subjects: np.ndarray, conditions: np.ndarray):
        self.scaler = StandardScaler().fit(X)
        Xs = self.scaler.transform(X)
        k = min(self.n_pca, Xs.shape[0] - 1, Xs.shape[1])
        self.pca = PCA(n_components=k, random_state=42).fit(Xs)
        Z = self.pca.transform(Xs)

        # Направление состояния: среднее внутрисубъектное (eyesclosed - eyesopen)
        if self.remove_state:
            diffs = []
            for s in np.unique(subjects):
                m_c = (subjects == s) & (conditions == "eyesclosed")
                m_o = (subjects == s) & (conditions == "eyesopen")
                if m_c.any() and m_o.any():
                    diffs.append(Z[m_c].mean(axis=0) - Z[m_o].mean(axis=0))
            u = np.mean(diffs, axis=0)
            u = u / (np.linalg.norm(u) + 1e-12)
            self.u_state = u
            Z = Z - np.outer(Z @ u, u)
        else:
            self.u_state = None

        # WCCN: внутрисубъектная ковариация (подавляет шум окон, состояние и сдвиг визитов)
        Zc = np.empty_like(Z)
        for s in np.unique(subjects):
            m = subjects == s
            Zc[m] = Z[m] - Z[m].mean(axis=0, keepdims=True)
        W = (Zc.T @ Zc) / len(Z)
        d = W.shape[0]
        W_reg = (1.0 - self.reg) * W + self.reg * (np.trace(W) / d) * np.eye(d)
        vals, vecs = np.linalg.eigh(W_reg)
        vals = np.clip(vals, 1e-8, None)
        self.whiten = (vecs * (1.0 / np.sqrt(vals))) @ vecs.T
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = self.pca.transform(self.scaler.transform(X))
        if self.u_state is not None:
            Z = Z - np.outer(Z @ self.u_state, self.u_state)
        return l2_norm(Z @ self.whiten)

    def to_dict(self):
        return {
            "n_pca": self.n_pca,
            "reg": self.reg,
            "remove_state": self.remove_state,
            "scaler": self.scaler,
            "pca": self.pca,
            "u_state": self.u_state,
            "whiten": self.whiten,
        }


def center_by_subject_gallery(X: np.ndarray, subjects: np.ndarray, roles: np.ndarray, ref_subjects: np.ndarray | None = None):
    """Вычитает из каждого окна среднее 10 gallery-окон указанного человека (только известные subject)."""
    if ref_subjects is None:
        ref_subjects = subjects
    means = {}
    for s in np.unique(subjects[roles == "gallery"]):
        m = (subjects == s) & (roles == "gallery")
        means[s] = X[m].mean(axis=0)
    global_mean = X[roles == "gallery"].mean(axis=0)
    out = np.empty_like(X)
    for i, s in enumerate(ref_subjects):
        out[i] = X[i] - means.get(s, global_mean)
    return out


def predict_identity(emb_g: np.ndarray, subj_g: np.ndarray, emb_q: np.ndarray):
    uniq = np.unique(subj_g)
    protos = l2_norm(np.vstack([emb_g[subj_g == s].mean(axis=0) for s in uniq]))
    sims = emb_q @ protos.T  # (n_q, n_subj)
    best = sims.argmax(axis=1)
    return uniq[best], sims


def eval_retrieval_p10(sim_mat, q_subj, q_cond, g_subj, g_cond, exclude_subj=None):
    """Средняя Precision@10; релевантен тот же режим глаз у ДРУГОГО человека."""
    scores = []
    for i in range(len(q_subj)):
        s = sim_mat[i].copy()
        if exclude_subj is not None:
            s[g_subj == exclude_subj[i]] = -np.inf
        top10 = np.argsort(-s, kind="mergesort")[:10]
        rel = (g_cond[top10] == q_cond[i]) & (g_subj[top10] != q_subj[i])
        scores.append(rel.mean())
    return float(np.mean(scores))


def main():
    meta = rows("archive")
    tr = load_split_table([r for r in meta if r["split"] == "train"])
    va = load_split_table([r for r in meta if r["split"] == "validation"])
    te = load_split_table([r for r in meta if r["split"] == "test"])

    # ---------- Подбор гиперпараметров IDENTITY через LOSO CV на train ----------
    print("=== 1) Подбор IdentityTransformer (LOSO CV на train) ===")
    tr_subjs_uniq = np.unique(tr["subjects"])
    best_id_cfg, best_id_cv = None, -1.0
    for n_pca in [24, 36, 48, 64]:
        for reg in [0.15, 0.35, 0.6, 0.85, 1.0]:
            hits = []
            for hold_s in tr_subjs_uniq:
                m_fit = tr["subjects"] != hold_s
                tf = IdentityTransformer(n_pca=n_pca, reg=reg, remove_state=True).fit(
                    tr["X_id"][m_fit], tr["subjects"][m_fit], tr["conditions"][m_fit]
                )
                mg = tr["roles"] == "gallery"
                mq = (tr["roles"] == "query") & (tr["subjects"] == hold_s)
                pred_s, _ = predict_identity(tf.transform(tr["X_id"][mg]), tr["subjects"][mg], tf.transform(tr["X_id"][mq]))
                hits.extend((pred_s == hold_s).tolist())
            acc = float(np.mean(hits))
            if acc > best_id_cv:
                best_id_cv = acc
                best_id_cfg = (n_pca, reg)
    print(f"Best Identity cfg (n_pca, reg) = {best_id_cfg}, LOSO Top-1 = {best_id_cv:.3f}")

    id_tf = IdentityTransformer(n_pca=best_id_cfg[0], reg=best_id_cfg[1], remove_state=True).fit(
        tr["X_id"], tr["subjects"], tr["conditions"]
    )
    va_mg, va_mq = va["roles"] == "gallery", va["roles"] == "query"
    va_pred_s, _ = predict_identity(
        id_tf.transform(va["X_id"][va_mg]), va["subjects"][va_mg], id_tf.transform(va["X_id"][va_mq])
    )
    print(f"Validation Identity Top-1 = {(va_pred_s == va['subjects'][va_mq]).mean():.3f} "
          f"({(va_pred_s == va['subjects'][va_mq]).sum()}/{va_mq.sum()})")

    # ---------- Подбор RETRIEVAL (разделение субъекта и состояния) ----------
    print("\n=== 2) Подбор State Classifier для Retrieval (LOSO CV на train) ===")
    tr_X_st_c = center_by_subject_gallery(tr["X_st"], tr["subjects"], tr["roles"])
    y_tr = (tr["conditions"] == "eyesclosed").astype(int)
    best_c_raw, best_acc_raw = 0.1, -1.0
    best_c_cen, best_acc_cen = 0.1, -1.0

    for C in [0.01, 0.05, 0.1, 0.3, 1.0, 3.0]:
        ok_raw, ok_cen = [], []
        for hold_s in tr_subjs_uniq:
            m_fit = tr["subjects"] != hold_s
            m_ev = (tr["subjects"] == hold_s) & (tr["roles"] == "query")
            m_ev_g = (tr["subjects"] == hold_s) & (tr["roles"] == "gallery")

            sc1 = StandardScaler().fit(tr["X_st"][m_fit])
            clf1 = LogisticRegression(C=C, max_iter=2000).fit(sc1.transform(tr["X_st"][m_fit]), y_tr[m_fit])
            ok_raw.extend((clf1.predict(sc1.transform(tr["X_st"][m_ev])) == y_tr[m_ev]).tolist())

            sc2 = StandardScaler().fit(tr_X_st_c[m_fit])
            clf2 = LogisticRegression(C=C, max_iter=2000).fit(sc2.transform(tr_X_st_c[m_fit]), y_tr[m_fit])
            ok_cen.extend((clf2.predict(sc2.transform(tr_X_st_c[m_ev_g])) == y_tr[m_ev_g]).tolist())

        if np.mean(ok_raw) > best_acc_raw:
            best_acc_raw, best_c_raw = float(np.mean(ok_raw)), C
        if np.mean(ok_cen) > best_acc_cen:
            best_acc_cen, best_c_cen = float(np.mean(ok_cen)), C

    print(f"Best raw query C={best_c_raw}, LOSO acc={best_acc_raw:.3f}")
    print(f"Best subj-centered gallery C={best_c_cen}, LOSO acc={best_acc_cen:.3f}")

    # Финальное обучение на всём train
    sc_raw = StandardScaler().fit(tr["X_st"])
    clf_raw = LogisticRegression(C=best_c_raw, max_iter=2000).fit(sc_raw.transform(tr["X_st"]), y_tr)

    sc_cen = StandardScaler().fit(tr_X_st_c)
    clf_cen = LogisticRegression(C=best_c_cen, max_iter=2000).fit(sc_cen.transform(tr_X_st_c), y_tr)

    # Проверка на validation: raw vs centered query (по predicted_subject), с исключением predicted_subject
    va_X_st_g_c = center_by_subject_gallery(va["X_st"], va["subjects"], va["roles"])[va_mg]
    va_pg = clf_cen.predict_proba(sc_cen.transform(va_X_st_g_c))[:, 1]
    va_pq_raw = clf_raw.predict_proba(sc_raw.transform(va["X_st"][va_mq]))[:, 1]

    # Вариант с центрированием query по predicted_subject (без утечки истинного subject!)
    va_ref = va["subjects"].copy()
    va_ref[va_mq] = va_pred_s
    va_X_st_q_c = center_by_subject_gallery(va["X_st"], va["subjects"], va["roles"], ref_subjects=va_ref)[va_mq]
    va_pq_cen = clf_cen.predict_proba(sc_cen.transform(va_X_st_q_c))[:, 1]

    sim_va_raw = np.outer(va_pq_raw, va_pg) + np.outer(1.0 - va_pq_raw, 1.0 - va_pg)
    sim_va_cen = np.outer(va_pq_cen, va_pg) + np.outer(1.0 - va_pq_cen, 1.0 - va_pg)

    print(f"Val state acc (query raw):      {((va_pq_raw >= 0.5) == (va['conditions'][va_mq] == 'eyesclosed')).mean():.3f}")
    print(f"Val state acc (query pred-ctr): {((va_pq_cen >= 0.5) == (va['conditions'][va_mq] == 'eyesclosed')).mean():.3f}")
    print(f"Val state acc (gallery ctr):    {((va_pg >= 0.5) == (va['conditions'][va_mg] == 'eyesclosed')).mean():.3f}")

    p10_raw = eval_retrieval_p10(sim_va_raw, va["subjects"][va_mq], va["conditions"][va_mq],
                                 va["subjects"][va_mg], va["conditions"][va_mg], exclude_subj=va_pred_s)
    p10_cen = eval_retrieval_p10(sim_va_cen, va["subjects"][va_mq], va["conditions"][va_mq],
                                 va["subjects"][va_mg], va["conditions"][va_mg], exclude_subj=va_pred_s)
    print(f"Val P@10 (query raw, excl pred_subj):      {p10_raw:.3f}")
    print(f"Val P@10 (query pred-ctr, excl pred_subj): {p10_cen:.3f}")

    # Проверка разделения признаков (disentanglement) на validation gallery
    emb_id_va = id_tf.transform(va["X_id"][va_mg])
    probe_cond = LogisticRegression(max_iter=1000).fit(
        id_tf.transform(tr["X_id"]), y_tr
    ).score(emb_id_va, (va["conditions"][va_mg] == "eyesclosed").astype(int))
    print(f"\n=== 3) Проверка разделения: точность предсказания eyes по id-эмбеддингу = {probe_cond:.3f} (ближе к 0.50 = лучше) ===")

    # ---------- Применение на TEST (1 раз для сдачи) ----------
    # Безопасный выбор: raw query работает даже если identity ошибётся; если identity ~1.0 и cen лучше — можно переключить
    USE_CENTERED_QUERY = (p10_cen > p10_raw) and ((va_pred_s == va["subjects"][va_mq]).mean() >= 0.9)
    print(f"\nUSE_CENTERED_QUERY = {USE_CENTERED_QUERY}")

    te_mg, te_mq = te["roles"] == "gallery", te["roles"] == "query"
    te_q_ids = te["ids"][te_mq]
    te_g_ids = te["ids"][te_mg]
    te_g_subjs = te["subjects"][te_mg]

    te_pred_s, _ = predict_identity(
        id_tf.transform(te["X_id"][te_mg]), te_g_subjs, id_tf.transform(te["X_id"][te_mq])
    )

    te_X_st_g_c = center_by_subject_gallery(te["X_st"], te["subjects"], te["roles"])[te_mg]
    te_pg = clf_cen.predict_proba(sc_cen.transform(te_X_st_g_c))[:, 1]
    if USE_CENTERED_QUERY:
        te_ref = te["subjects"].copy()
        te_ref[te_mq] = te_pred_s
        te_X_st_q_c = center_by_subject_gallery(te["X_st"], te["subjects"], te["roles"], ref_subjects=te_ref)[te_mq]
        te_pq = clf_cen.predict_proba(sc_cen.transform(te_X_st_q_c))[:, 1]
    else:
        te_pq = clf_raw.predict_proba(sc_raw.transform(te["X_st"][te_mq]))[:, 1]

    sim_te = np.outer(te_pq, te_pg) + np.outer(1.0 - te_pq, 1.0 - te_pg)

    # ---------- Сохранение в точном порядке шаблонов ----------
    with open(ROOT / "templates" / "identity.csv", encoding="utf-8-sig") as f:
        tpl_id_order = [r["query_id"] for r in csv.DictReader(f)]
    q_to_idx = {qid: i for i, qid in enumerate(te_q_ids)}

    valid_subjs = set(te_g_subjs.tolist())
    id_out = OUT_DIR / "identity.csv"
    with open(id_out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "predicted_subject"])
        for qid in tpl_id_order:
            ps = str(te_pred_s[q_to_idx[qid]])
            assert ps in valid_subjs
            w.writerow([qid, ps])

    ret_out = OUT_DIR / "retrieval.csv"
    with open(ret_out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "rank", "archive_id", "similarity"])
        for qid in tpl_id_order:
            qi = q_to_idx[qid]
            s = sim_te[qi].copy()
            ps = te_pred_s[qi]
            s[te_g_subjs == ps] = -np.inf  # исключаем окна того же (предсказанного) человека
            top10 = np.argsort(-s, kind="mergesort")[:10]
            sims_10 = s[top10]
            ids_10 = te_g_ids[top10]
            assert len(set(ids_10)) == 10
            assert np.isfinite(sims_10).all()
            assert np.all(np.diff(sims_10) <= 0.0)
            for rank, (aid, sim_val) in enumerate(zip(ids_10, sims_10), start=1):
                w.writerow([qid, rank, str(aid), f"{float(sim_val):.8f}"])

    joblib.dump(
        {
            "identity_transform": id_tf.to_dict(),
            "state_scaler_raw": sc_raw,
            "state_clf_raw": clf_raw,
            "state_scaler_centered": sc_cen,
            "state_clf_centered": clf_cen,
            "use_centered_query": USE_CENTERED_QUERY,
        },
        OUT_DIR / "models_3_1.joblib",
    )
    print(f"\nГотово! Файлы сохранены в {OUT_DIR}: identity.csv, retrieval.csv, models_3_1.joblib")


if __name__ == "__main__":
    main()
