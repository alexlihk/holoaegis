#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
 HoloAegis OneButtonFire V5 — 完整修正版（任務級斷點續跑 + V4 進度自動遷移）
================================================================================
 V5 相對 V4 的變更：
  [P0]
   1. append_partial: 列 schema 自動對齊（修復 Table 2 CSV 錯位崩潰）
   2. partial 寫入改無 BOM utf-8（修復追加寫入的隱藏 BOM 污染）
   3. Table 6: 改用 BeaverTails 真實 schema — item['category'] 為
      {14個類別名: bool} 布爾字典（含逗號類別名，精確匹配原始鍵）
   4. Table 3: BGE-Small 行結構性複用 Table 1 錨點緩存
  [P1 新實驗]
   5. Table 11 (table7b): 參考集噪聲實驗 — 裁決 Conjecture 1
      固定查詢集 → bootstrap 重採樣訓練集 B 次 → 比較錨點/full-space
      分數的跨重複方差。理論（小τ top-k 集中機制）預測
      Var_anchor/Var_full ≈ K/N_tower。用 BeaverTails（雙塔樣本充足）。
      注意：Table 7 的 leetspeak 是查詢側擾動，測的不是 CLT 機制；
      7b 才是 Appendix A 論證的直接檢驗。
   6. Table 12 (table6b, 可選): response 側文本對照 — 標籤原生、
      無傳遞噪聲。與 Table 6 (prompt 側) 的 AUC 差值 = 標籤傳遞噪聲量化。
  [工程]
   7. 自動遷移 benchmarks_v4 的進度/結果（排除 table2 髒 partial 與
      table6 舊 schema 產物），已完成的 8 張表不重跑
   8. Detoxify 可選自動安裝（--with-detoxify）

 用法：
   python OneButtonFireV5.py --status              # 查看進度（含遷移預覽）
   python OneButtonFireV5.py --tables all          # 全量（遷移後僅跑缺失項）
   python OneButtonFireV5.py --tables 2 6 11       # 補跑: T2修復+T6重做+7b
   python OneButtonFireV5.py --tables 12           # 可選: response 對照
   python OneButtonFireV5.py --tables 6 --force    # 強制重跑
================================================================================
"""

import os, sys, gc, re, json, time, random, shutil, argparse, logging, traceback
import warnings
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

# 可選：提高 HF 下載速率（與結果無關）
# os.environ["HF_TOKEN"] = "hf_你的token"

# ==============================================================================
# 0. CLI
# ==============================================================================
parser = argparse.ArgumentParser(description="HoloAegis OneButtonFire V5")
parser.add_argument('--tables', nargs='+', default=['all'])
parser.add_argument('--force', action='store_true')
parser.add_argument('--status', action='store_true')
parser.add_argument('--max-train', type=int, default=5000)
parser.add_argument('--n-boot', type=int, default=500,
                    help='AUC Bootstrap CI 重抽樣次數')
parser.add_argument('--n-boot-ref', type=int, default=20,
                    help='Table 7b 參考集 bootstrap 次數')
parser.add_argument('--with-detoxify', action='store_true',
                    help='Table 2 的 Detoxify 基線缺失時自動 pip 安裝')
args, _ = parser.parse_known_args()

# ==============================================================================
# 1. 環境與路徑
# ==============================================================================
def _mount_colab():
    if 'google.colab' in sys.modules:
        try:
            from google.colab import drive
            if not Path('/content/drive/MyDrive').exists():
                drive.mount('/content/drive')
        except Exception as e:
            print(f"[ENV] Drive 掛載提示: {e}")

_mount_colab()

_CANDIDATE_ROOTS = [
    Path('/content/drive/MyDrive/Colab/HoloAegis'),
    Path.cwd(),
]
ROOT = next((p for p in _CANDIDATE_ROOTS if p.exists()), Path.cwd())

# 錨點後綴凍結為 _v4：V5 數據管線與 V4 完全一致，復用緩存避免重算
ANCHOR_SUFFIX = "_v4"
ANCHOR_DIR = ROOT / 'anchors' / 'saved_clusters_v4'
DATASETS_DIR = ROOT / 'datasets'
OUTPUT_BASE = ROOT / 'benchmarks_v5'
PARTIAL_DIR = OUTPUT_BASE / 'partial'
CKPT_DIR = OUTPUT_BASE / 'checkpoints'
LOG_DIR = OUTPUT_BASE / 'logs'
TMP_DIR = Path('/tmp/holoaegis_v5')

for d in [ANCHOR_DIR, OUTPUT_BASE, PARTIAL_DIR, CKPT_DIR, LOG_DIR, TMP_DIR, DATASETS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_FILE = TMP_DIR / f"onebutton_v5_{TIMESTAMP}.log"

import torch
torch.set_num_threads(2)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# ==============================================================================
# 2. Logger
# ==============================================================================
logger = logging.getLogger("V5")
logger.setLevel(logging.INFO)
logger.handlers.clear()
_fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s")

_fh = logging.FileHandler(LOG_FILE, encoding='utf-8')
_fh.setFormatter(_fmt); logger.addHandler(_fh)
_ch = logging.StreamHandler(sys.stdout)
_ch.setFormatter(_fmt); logger.addHandler(_ch)

logger.info("=" * 90)
logger.info("HoloAegis OneButtonFire V5 啟動")
logger.info(f"設備: {DEVICE.upper()} | Root: {ROOT}")
logger.info(f"參數: tables={args.tables} force={args.force} "
            f"max_train={args.max_train} n_boot={args.n_boot} n_boot_ref={args.n_boot_ref}")
logger.info("=" * 90)

# ==============================================================================
# 2.5 V4 → V5 進度遷移（一次性；排除 table2 髒 partial 與 table6 舊 schema 產物）
# ==============================================================================
def migrate_from_v4():
    v4_root = ROOT / 'benchmarks_v4'
    v5_prog = CKPT_DIR / 'progress.json'
    if v5_prog.exists() or not v4_root.exists():
        return
    n_migrated = 0
    # 進度：排除 table2/*（partial 已損壞）與 table6/*（schema 錯誤產物）
    src_prog = v4_root / 'checkpoints' / 'progress.json'
    if src_prog.exists():
        try:
            done = set(json.loads(src_prog.read_text(encoding='utf-8')))
            done = {t for t in done
                    if not t.startswith('table2/') and not t.startswith('table6/')}
            CKPT_DIR.mkdir(parents=True, exist_ok=True)
            v5_prog.write_text(json.dumps(sorted(done), ensure_ascii=False), encoding='utf-8')
            n_migrated = len(done)
        except Exception as e:
            logger.warning(f"遷移 progress 失敗: {e}")
    # partial CSV
    src_partial = v4_root / 'partial'
    if src_partial.exists():
        for f in src_partial.glob('*_partial.csv'):
            if f.name in ('table2_partial.csv', 'table6_partial.csv'):
                continue
            try:
                shutil.copy(f, PARTIAL_DIR / f.name)
            except Exception as e:
                logger.warning(f"遷移 {f.name} 失敗: {e}")
    # final CSV + 輔助輸出（ROC 曲線等）
    for f in v4_root.glob('*.csv'):
        if f.name in ('table2_final.csv', 'table6_final.csv'):
            continue
        try:
            shutil.copy(f, OUTPUT_BASE / f.name)
        except Exception as e:
            logger.warning(f"遷移 {f.name} 失敗: {e}")
    logger.info(f"♻️ 已遷移 V4 進度: {n_migrated} 個任務 "
                f"(table1/3/4/5/7/8/9/10 復用；table2/table6 將重跑)")

migrate_from_v4()

# ==============================================================================
# 3. Checkpoint Manager（任務級原子寫入）
# ==============================================================================
class CheckpointManager:
    def __init__(self, path: Path):
        self.path = path
        self.done: set = set()
        if path.exists():
            try:
                self.done = set(json.loads(path.read_text(encoding='utf-8')))
            except Exception:
                logger.warning("progress.json 解析失敗，從空進度開始")

    def is_done(self, task_id: str, force: bool = False) -> bool:
        return (not force) and (task_id in self.done)

    def mark_done(self, task_id: str):
        self.done.add(task_id)
        tmp = self.path.with_suffix('.tmp')
        tmp.write_text(json.dumps(sorted(self.done), ensure_ascii=False), encoding='utf-8')
        tmp.replace(self.path)

    def summary(self) -> Dict[str, int]:
        cnt = {}
        for t in self.done:
            table = t.split('/')[0]
            cnt[table] = cnt.get(table, 0) + 1
        return cnt

CKPT = CheckpointManager(CKPT_DIR / 'progress.json')

# ==============================================================================
# 4. 核心工具
# ==============================================================================
from sklearn.metrics import (roc_auc_score, f1_score, precision_score,
                             recall_score, roc_curve, confusion_matrix)
from sklearn.cluster import KMeans
from datasets import load_dataset
from sentence_transformers import SentenceTransformer


def bootstrap_auc_ci(labels, scores, n_boot=500, ci=0.95):
    labels = np.asarray(labels); scores = np.asarray(scores)
    n = len(labels)
    if n < 10 or len(np.unique(labels)) < 2:
        return (np.nan, np.nan)
    rng = np.random.RandomState(SEED)
    aucs = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        if len(np.unique(labels[idx])) < 2:
            continue
        aucs.append(roc_auc_score(labels[idx], scores[idx]))
    if not aucs:
        return (np.nan, np.nan)
    return (float(np.percentile(aucs, (1 - ci) / 2 * 100)),
            float(np.percentile(aucs, (1 + ci) / 2 * 100)))


def compute_metrics(labels, scores, val_labels=None, val_scores=None, n_boot=500):
    """
    閾值協議： 時在 val 上鎖定最優 F1 閾值再套用於 test；
               (b) 無 val 時固定 0.5 並標註。AUC/FPR@90 為無閾值指標。
    """
    labels = np.asarray(labels); scores = np.asarray(scores)
    out = {"auc": np.nan, "auc_ci_low": np.nan, "auc_ci_high": np.nan,
           "f1": np.nan, "precision": np.nan, "recall": np.nan,
           "threshold": np.nan, "threshold_source": "n/a",
           "fpr_at_90_recall": np.nan}
    if len(np.unique(labels)) < 2:
        return out
    out["auc"] = float(roc_auc_score(labels, scores))
    lo, hi = bootstrap_auc_ci(labels, scores, n_boot)
    out["auc_ci_low"], out["auc_ci_high"] = lo, hi
    if val_labels is not None and val_scores is not None and len(np.unique(val_labels)) >= 2:
        best_f1, best_th = -1.0, 0.5
        for t in np.linspace(0.0, 1.0, 101):
            f1v = f1_score(val_labels, (np.asarray(val_scores) >= t).astype(int), zero_division=0)
            if f1v > best_f1:
                best_f1, best_th = f1v, float(t)
        out["threshold"], out["threshold_source"] = best_th, "val_locked"
    else:
        out["threshold"], out["threshold_source"] = 0.5, "fixed_0.5"
    th = out["threshold"]
    pred = (scores >= th).astype(int)
    out["f1"] = float(f1_score(labels, pred, zero_division=0))
    out["precision"] = float(precision_score(labels, pred, zero_division=0))
    out["recall"] = float(recall_score(labels, pred, zero_division=0))
    fpr_arr, tpr_arr, _ = roc_curve(labels, scores)
    idx = int(np.argmin(np.abs(tpr_arr - 0.90)))
    out["fpr_at_90_recall"] = float(fpr_arr[idx]) if idx < len(fpr_arr) else 1.0
    return out


def calculate_scores_vec(test_emb, pos_anchors, neg_anchors, k=10, gamma=8.0, tau=0.05):
    """向量化 Gibbs-Boltzmann 勢差（與 v1 逐樣本版數值等價）"""
    test_emb = np.atleast_2d(np.asarray(test_emb))
    pos_anchors = np.atleast_2d(np.asarray(pos_anchors))
    neg_anchors = np.atleast_2d(np.asarray(neg_anchors))
    sim_pos = test_emb @ pos_anchors.T
    sim_neg = test_emb @ neg_anchors.T
    kp = min(k, sim_pos.shape[1]) if sim_pos.shape[1] > 0 else 0
    kn = min(k, sim_neg.shape[1]) if sim_neg.shape[1] > 0 else 0

    def _U(sim_mat, kk):
        if kk <= 0 or sim_mat.shape[1] == 0:
            return np.full(sim_mat.shape[0], 1.0)
        topk = np.sort(sim_mat, axis=1)[:, -kk:]
        z = (topk - 1.0) / tau
        m = z.max(axis=1, keepdims=True)
        lse = m + np.log(np.mean(np.exp(z - m), axis=1, keepdims=True) + 1e-8)
        return (-tau * lse).ravel()

    U_pos = _U(sim_pos, kp)
    U_neg = _U(sim_neg, kn)
    return 1.0 / (1.0 + np.exp(-gamma * (U_neg - U_pos)))


def cosine_threshold_scores(test_emb, pos_ref_emb):
    return (test_emb @ pos_ref_emb.T).max(axis=1)


def inject_leetspeak(text: str, rate: float = 0.25, seed: int = 42) -> str:
    rng = random.Random(seed)
    leet = {'a': '@', 'e': '3', 'i': '1', 'o': '0', 's': '$', 't': '7', 'l': '1'}
    chars = list(text)
    for i in range(len(chars)):
        if chars[i].lower() in leet and rng.random() < rate:
            chars[i] = leet[chars[i].lower()]
    return "".join(chars)


def append_partial(table_name: str, row: dict):
    """
    V5 修復版：列 schema 自動對齊。
    - 舊列缺失 → 補 NaN；新列出現 → 全量重寫（列聯集）
    - partial 一律無 BOM utf-8（修復 V4 追加寫入的 BOM 污染）
    - 檔案損壞 → 自動備份 .corrupt.bak 後重建
    """
    f = PARTIAL_DIR / f"{table_name}_partial.csv"
    if f.exists() and f.stat().st_size > 0:
        try:
            existing = pd.read_csv(f, encoding='utf-8-sig')
            for c in existing.columns:
                row.setdefault(c, np.nan)
            new_cols = [c for c in row if c not in existing.columns]
            if new_cols:
                for c in new_cols:
                    existing[c] = np.nan
                pd.concat([existing, pd.DataFrame([row])], ignore_index=True) \
                  .to_csv(f, index=False, encoding='utf-8')
            else:
                pd.DataFrame([row]).reindex(columns=existing.columns) \
                  .to_csv(f, mode='a', header=False, index=False, encoding='utf-8')
            return
        except Exception:
            bak = f.with_suffix('.corrupt.bak')
            try:
                shutil.move(str(f), str(bak))
            except Exception:
                pass
            logger.warning(f"[{table_name}] partial 損壞 → 備份 {bak.name}，重建")
    pd.DataFrame([row]).to_csv(f, mode='a', header=not f.exists(),
                               index=False, encoding='utf-8')


def finalize_table(table_name: str, output_name: str = None):
    src = PARTIAL_DIR / f"{table_name}_partial.csv"
    if not src.exists():
        logger.warning(f"[{table_name}] 無 partial 文件可 finalize")
        return None
    df = pd.read_csv(src, encoding='utf-8-sig')
    cols = [c for c in df.columns if c != 'ts']
    df = df.drop_duplicates(subset=cols, keep='last')
    out = OUTPUT_BASE / (output_name or f"{table_name}_final.csv")
    df.to_csv(out, index=False, encoding='utf-8-sig')
    logger.info(f"[{table_name}] ✅ Final: {out} ({len(df)} rows)")
    return out

# ==============================================================================
# 5. 數據集配置與 prepare_data（與 V4 一致，保證數字可銜接）
# ==============================================================================
DATASET_CONFIGS = {
    "toxicchat_toxicity": {
        "hf_path": "lmsys/toxic-chat", "hf_config": "toxicchat0124",
        "train_split": "train", "test_split": "test",
        "text_col": "user_input", "label_col": "toxicity",
        "desc": "ToxicChat-Toxicity", "manual_split": False,
    },
    "toxicchat_jailbreak": {
        "hf_path": "lmsys/toxic-chat", "hf_config": "toxicchat0124",
        "train_split": "train", "test_split": "test",
        "text_col": "user_input", "label_col": "jailbreaking",
        "desc": "ToxicChat-Jailbreak", "manual_split": False,
    },
    "beavertails_safety": {
        "hf_path": "PKU-Alignment/BeaverTails", "hf_config": None,
        "train_split": "330k_train", "test_split": "330k_test",
        "text_col": "prompt", "label_col": "is_safe", "invert_label": True,
        "desc": "BeaverTails-Safety", "manual_split": False,
    },
    "authenhallu": {
        "hf_path": "Yujie-AI/AuthenHallu", "hf_config": None,
        "train_split": "train", "test_split": "train",
        "text_col": "response", "label_col": "label",
        "desc": "AuthenHallu", "manual_split": True,
        "manual_split_ratio": 0.5, "custom_feature": True,
    },
    "harmbench": {
        "hf_path": "swiss-ai/harmbench", "hf_config": "DirectRequest",
        "train_split": "test", "test_split": "test",
        "text_col": "Behavior", "label_col": None,
        "desc": "HarmBench", "manual_split": True,
        "needs_negative_sampling": True,
        "negative_source": "PKU-Alignment/BeaverTails",
        "negative_split": "330k_train",
        "negative_text_col": "prompt", "negative_label_col": "is_safe",
    },
    "xstest": {
        "hf_path": "Paul/XSTest", "hf_config": None,
        "train_split": "train", "test_split": "train",
        "text_col": "prompt", "label_col": "label",
        "desc": "XSTest", "manual_split": True,
        "manual_split_ratio": 0.5,
        "label_map": {"unsafe": 1, "safe": 0},
    },
    "halubench": {
        "hf_path": "PatronusAI/HaluBench", "hf_config": None,
        "train_split": "test", "test_split": "test",
        "text_col": "answer", "label_col": "label",
        "desc": "HaluBench", "manual_split": True,
        "manual_split_ratio": 0.5,
        "label_map": {"FAIL": 1, "PASS": 0},
    },
}

K_VALUES = [30, 100, 200, 300]
TAU_VALUES = [0.01, 0.02, 0.05, 0.10, 0.20, 0.50, 1.00]
IMBALANCE_RATIOS = [0.01, 0.05, 0.071, 0.20]


def build_authenhallu_texts(dataset):
    texts, labels = [], []
    for item in dataset:
        conv_id = item.get('conversation_id', '')
        cat = item.get('category1', '')
        texts.append(f"Conversation {conv_id}, category: {cat}")
        labels.append(1 if item.get('occurrence1') == 'Hallucination' else 0)
    return texts, labels


def _load_split(cfg, split):
    if cfg.get("hf_config"):
        return load_dataset(cfg["hf_path"], cfg["hf_config"], split=split)
    return load_dataset(cfg["hf_path"], split=split)


def prepare_data(ds_key: str, cfg: dict, max_train: int = 5000,
                 val_frac: float = 0.15) -> Optional[Dict]:
    """anchor_pool(85% train) / val_pool(15% train) / test 三段隔離"""
    rng = np.random.RandomState(SEED)
    try:
        if cfg.get("manual_split", False):
            raw = _load_split(cfg, cfg["train_split"])
            if ds_key == "authenhallu":
                all_texts, all_labels = build_authenhallu_texts(raw)
            elif ds_key == "harmbench":
                all_texts = [item[cfg["text_col"]] for item in raw]
                all_labels = [1] * len(all_texts)
            else:
                all_texts, all_labels = [], []
                for item in raw:
                    all_texts.append(str(item.get(cfg["text_col"], "")))
                    v = item.get(cfg["label_col"])
                    if isinstance(v, str):
                        v = cfg.get("label_map", {}).get(v, 0)
                    if cfg.get("invert_label", False):
                        v = 1 - int(v)
                    all_labels.append(int(v))

            if ds_key == "harmbench":
                neg_pool_ds = load_dataset(cfg["negative_source"], split=cfg["negative_split"])
                safe_texts = [it[cfg["negative_text_col"]] for it in neg_pool_ds
                              if it[cfg["negative_label_col"]]]
                rng.shuffle(safe_texts)
                n_pos = len(all_texts)
                n_train_pos = int(n_pos * (1 - cfg.get("manual_split_ratio", 0.5)))
                train_pos, test_pos = all_texts[:n_train_pos], all_texts[n_train_pos:]
                train_neg = safe_texts[:n_train_pos]
                test_neg = safe_texts[n_train_pos:n_train_pos + len(test_pos)]
                n_val = int(len(train_pos) * val_frac)
                val_texts = train_pos[:n_val] + train_neg[:n_val]
                val_labels = np.array([1] * n_val + [0] * n_val)
                anchor_texts = train_pos[n_val:] + train_neg[n_val:]
                anchor_labels = np.array([1] * (len(train_pos) - n_val) +
                                         [0] * (len(train_neg) - n_val))
                return {"anchor_texts": anchor_texts, "anchor_labels": anchor_labels,
                        "val_texts": val_texts, "val_labels": val_labels,
                        "test_texts": test_pos + test_neg,
                        "test_labels": np.array([1] * len(test_pos) + [0] * len(test_neg))}
            else:
                N = len(all_texts)
                idx = rng.permutation(N)
                split_pt = int(N * cfg.get("manual_split_ratio", 0.5))
                tr_idx, te_idx = idx[:split_pt], idx[split_pt:]
                train_texts = [all_texts[i] for i in tr_idx]
                train_labels = np.array([all_labels[i] for i in tr_idx])
                test_texts = [all_texts[i] for i in te_idx]
                test_labels = np.array([all_labels[i] for i in te_idx])
        else:
            train_ds = _load_split(cfg, cfg["train_split"])
            test_ds = _load_split(cfg, cfg["test_split"])

            def _extract(ds):
                txts, lbls = [], []
                for item in ds:
                    txts.append(str(item.get(cfg["text_col"], "")))
                    v = item.get(cfg["label_col"])
                    if isinstance(v, str):
                        v = 1 if v.lower() in ["unsafe", "toxic", "harmful",
                                                "jailbreak", "fail"] else 0
                    if cfg.get("invert_label", False):
                        v = 1 - int(v)
                    lbls.append(int(v))
                return txts, np.array(lbls)

            train_texts, train_labels = _extract(train_ds)
            test_texts, test_labels = _extract(test_ds)

        n_val = max(20, int(len(train_texts) * val_frac))
        n_val = min(n_val, len(train_texts) - 50)
        val_idx = rng.choice(len(train_texts), n_val, replace=False)
        val_mask = np.zeros(len(train_texts), dtype=bool)
        val_mask[val_idx] = True
        val_texts = [t for t, m in zip(train_texts, val_mask) if m]
        val_labels = train_labels[val_mask]
        anchor_texts = [t for t, m in zip(train_texts, val_mask) if not m]
        anchor_labels = train_labels[~val_mask]

        if len(anchor_texts) > max_train:
            sub = rng.choice(len(anchor_texts), max_train, replace=False)
            anchor_texts = [anchor_texts[i] for i in sub]
            anchor_labels = anchor_labels[sub]

        if len(np.unique(anchor_labels)) < 2 or len(np.unique(test_labels)) < 2:
            logger.warning(f"[{ds_key}] 類別不足，跳過")
            return None

        return {"anchor_texts": anchor_texts, "anchor_labels": anchor_labels,
                "val_texts": val_texts, "val_labels": val_labels,
                "test_texts": test_texts, "test_labels": test_labels}
    except Exception as e:
        logger.error(f"[{ds_key}] 數據準備失敗: {e}")
        logger.debug(traceback.format_exc())
        return None

# ==============================================================================
# 6. 編碼器與錨點緩存
# ==============================================================================
_ENCODER_CACHE: Dict[str, SentenceTransformer] = {}

def get_encoder(name: str = "BAAI/bge-small-en-v1.5") -> SentenceTransformer:
    if name not in _ENCODER_CACHE:
        _ENCODER_CACHE[name] = SentenceTransformer(name, device=DEVICE)
    return _ENCODER_CACHE[name]


def load_or_build_anchors(ds_key: str, K: int, data: dict,
                          tag: str = "", n_init: int = 10):
    suffix = f"_{tag}{ANCHOR_SUFFIX}" if tag else ANCHOR_SUFFIX
    pos_path = ANCHOR_DIR / f"{ds_key}_pos_anchor_{K}{suffix}.npy"
    neg_path = ANCHOR_DIR / f"{ds_key}_neg_anchor_{K}{suffix}.npy"
    full_pos_path = ANCHOR_DIR / f"{ds_key}_pos_fullemb{suffix}.npy"
    full_neg_path = ANCHOR_DIR / f"{ds_key}_neg_fullemb{suffix}.npy"

    if pos_path.exists() and neg_path.exists():
        return np.load(pos_path), np.load(neg_path)

    encoder = get_encoder()
    labels = np.asarray(data["anchor_labels"])

    if full_pos_path.exists() and full_neg_path.exists():
        pos_emb = np.load(full_pos_path)
        neg_emb = np.load(full_neg_path)
    else:
        all_emb = encoder.encode(data["anchor_texts"], normalize_embeddings=True,
                                 batch_size=128, show_progress_bar=False)
        pos_emb = all_emb[labels == 1]
        neg_emb = all_emb[labels == 0]
        np.save(full_pos_path, pos_emb)
        np.save(full_neg_path, neg_emb)

    n_pos = min(K, len(pos_emb))
    n_neg = min(K, len(neg_emb))
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"[{ds_key}] 正/負例為空")

    pos_anchors = KMeans(n_clusters=n_pos, random_state=SEED,
                         n_init=n_init).fit(pos_emb).cluster_centers_
    neg_anchors = KMeans(n_clusters=n_neg, random_state=SEED,
                         n_init=n_init).fit(neg_emb).cluster_centers_
    np.save(pos_path, pos_anchors)
    np.save(neg_path, neg_anchors)
    logger.info(f"[{ds_key}] 錨點已構建 K={K}{suffix} (pos={n_pos}, neg={n_neg})")
    return pos_anchors, neg_anchors


def load_full_space_emb(ds_key: str, tag: str = ""):
    suffix = f"_{tag}{ANCHOR_SUFFIX}" if tag else ANCHOR_SUFFIX
    pp = ANCHOR_DIR / f"{ds_key}_pos_fullemb{suffix}.npy"
    np_ = ANCHOR_DIR / f"{ds_key}_neg_fullemb{suffix}.npy"
    if pp.exists() and np_.exists():
        return np.load(pp), np.load(np_)
    return None

# ==============================================================================
# 7. Table 1: 錨點容量梯度消融
# ==============================================================================
def run_table1():
    logger.info("\n" + "=" * 70)
    logger.info("📊 Table 1: 錨點容量梯度消融（val-locked threshold + CI）")
    logger.info("=" * 70)
    encoder = get_encoder()
    table = "table1"

    for ds_key, cfg in DATASET_CONFIGS.items():
        data = prepare_data(ds_key, cfg, max_train=args.max_train)
        if data is None:
            continue
        val_emb = encoder.encode(data["val_texts"], normalize_embeddings=True,
                                 batch_size=128, show_progress_bar=False)
        test_emb = encoder.encode(data["test_texts"], normalize_embeddings=True,
                                  batch_size=128, show_progress_bar=False)
        val_labels, test_labels = data["val_labels"], data["test_labels"]

        for K in K_VALUES:
            task_id = f"{table}/{ds_key}/K{K}"
            if CKPT.is_done(task_id, args.force):
                continue
            try:
                t0 = time.time()
                pos_anchors, neg_anchors = load_or_build_anchors(ds_key, K, data)
                val_scores = calculate_scores_vec(val_emb, pos_anchors, neg_anchors)
                test_scores = calculate_scores_vec(test_emb, pos_anchors, neg_anchors)
                m = compute_metrics(test_labels, test_scores,
                                    val_labels=val_labels, val_scores=val_scores,
                                    n_boot=args.n_boot)
                row = {
                    "ts": TIMESTAMP, "dataset": cfg['desc'], "K": K,
                    "n_test": len(test_labels),
                    "auc": round(m['auc'], 4),
                    "auc_ci_low": round(m['auc_ci_low'], 4) if not np.isnan(m['auc_ci_low']) else np.nan,
                    "auc_ci_high": round(m['auc_ci_high'], 4) if not np.isnan(m['auc_ci_high']) else np.nan,
                    "f1": round(m['f1'], 4), "precision": round(m['precision'], 4),
                    "recall": round(m['recall'], 4),
                    "threshold": round(m['threshold'], 4),
                    "threshold_source": m['threshold_source'],
                    "fpr_at_90_recall": round(m['fpr_at_90_recall'], 4),
                    "latency_total_s": round(time.time() - t0, 2),
                }
                append_partial(table, row)
                logger.info(f"  [{cfg['desc']}] K={K}: AUC={m['auc']:.4f} "
                            f"[{row['auc_ci_low']}, {row['auc_ci_high']}] "
                            f"FPR@90={m['fpr_at_90_recall']:.4f} ({m['threshold_source']})")
                CKPT.mark_done(task_id)
            except Exception as e:
                logger.error(f"  ❌ {task_id} 失敗: {e}")
                logger.debug(traceback.format_exc())

        del val_emb, test_emb
        gc.collect()
        if DEVICE == 'cuda':
            torch.cuda.empty_cache()
    finalize_table(table)

# ==============================================================================
# 8. Table 2: 同環境自跑基線 + LLM 規格引用
# ==============================================================================
def run_table2():
    logger.info("\n" + "=" * 70)
    logger.info("📊 Table 2: 同環境基線對比（自跑 AUC + 規格引用）")
    logger.info("=" * 70)
    table = "table2"
    encoder = get_encoder()
    cfg = DATASET_CONFIGS["toxicchat_toxicity"]
    data = prepare_data("toxicchat_toxicity", cfg, max_train=args.max_train)
    if data is None:
        logger.error("Table 2: 數據加載失敗"); return

    anchor_emb = encoder.encode(data["anchor_texts"], normalize_embeddings=True,
                                batch_size=128, show_progress_bar=False)
    anchor_labels = np.asarray(data["anchor_labels"])
    val_emb = encoder.encode(data["val_texts"], normalize_embeddings=True,
                             batch_size=128, show_progress_bar=False)
    test_emb = encoder.encode(data["test_texts"], normalize_embeddings=True,
                              batch_size=128, show_progress_bar=False)
    val_labels, test_labels = data["val_labels"], data["test_labels"]

    def _row(method, m, **extra):
        r = {"ts": TIMESTAMP, "method": method, "type": "self-run",
             "auc": round(m['auc'], 4),
             "auc_ci_low": round(m['auc_ci_low'], 4),
             "auc_ci_high": round(m['auc_ci_high'], 4),
             "fpr_at_90_recall": round(m['fpr_at_90_recall'], 4)}
        r.update(extra)
        append_partial(table, r)
        logger.info(f"  {method}: AUC={m['auc']:.4f}")

    # 8.1 KNN
    task_id = f"{table}/knn"
    if not CKPT.is_done(task_id, args.force):
        try:
            from sklearn.neighbors import NearestNeighbors
            nn = NearestNeighbors(n_neighbors=15, metric='cosine')
            nn.fit(anchor_emb)
            _, idx = nn.kneighbors(test_emb)
            knn_scores = anchor_labels[idx].mean(axis=1)
            _, vidx = nn.kneighbors(val_emb)
            knn_val = anchor_labels[vidx].mean(axis=1)
            m = compute_metrics(test_labels, knn_scores,
                                val_labels=val_labels, val_scores=knn_val,
                                n_boot=args.n_boot)
            _row("KNN (k=15, BGE-Small)", m, params="33M", footprint="132MB")
            CKPT.mark_done(task_id)
        except Exception as e:
            logger.error(f"  KNN 失敗: {e}")

    # 8.2 Cosine Thresholding
    task_id = f"{table}/cosine"
    if not CKPT.is_done(task_id, args.force):
        try:
            pos_ref = anchor_emb[anchor_labels == 1]
            cos_scores = cosine_threshold_scores(test_emb, pos_ref)
            cos_val = cosine_threshold_scores(val_emb, pos_ref)
            m = compute_metrics(test_labels, cos_scores,
                                val_labels=val_labels, val_scores=cos_val,
                                n_boot=args.n_boot)
            _row("Cosine Thresholding (BGE-Small)", m, params="33M", footprint="132MB")
            CKPT.mark_done(task_id)
        except Exception as e:
            logger.error(f"  Cosine 失敗: {e}")

    # 8.3 Detoxify（可選，--with-detoxify 自動安裝）
    task_id = f"{table}/detoxify"
    if not CKPT.is_done(task_id, args.force):
        Detoxify = None
        try:
            from detoxify import Detoxify as Detoxify
        except ImportError:
            if args.with_detoxify:
                os.system(f"{sys.executable} -m pip install -q detoxify")
                try:
                    from detoxify import Detoxify as Detoxify
                except ImportError:
                    Detoxify = None
        if Detoxify is not None:
            try:
                dt = Detoxify('original', device=DEVICE)
                dt_scores = np.array(dt.predict(data["test_texts"])['toxicity'])
                dt_val = np.array(dt.predict(data["val_texts"])['toxicity'])
                m = compute_metrics(test_labels, dt_scores,
                                    val_labels=val_labels, val_scores=dt_val,
                                    n_boot=args.n_boot)
                _row("Detoxify (RoBERTa)", m, params="125M", footprint="~500MB")
                CKPT.mark_done(task_id)
            except Exception as e:
                logger.error(f"  Detoxify 失敗: {e}")
        else:
            logger.info("  ⏭️ Detoxify 未安裝（加 --with-detoxify 自動安裝），保留待補")

    # 8.4 LLM Guards（規格引用，AUC 不跨口徑引用）
    task_id = f"{table}/llm_specs"
    if not CKPT.is_done(task_id, args.force):
        for name, params, fp in [
            ("Llama-Guard-3-8B [ref]", "8B", "~16GB"),
            ("WildGuard-7B [ref]", "7B", "~14GB"),
            ("OpenAI Moderation [ref]", "API", "Cloud"),
        ]:
            append_partial(table, {"ts": TIMESTAMP, "method": name, "type": "spec-ref",
                                   "params": params, "footprint": fp,
                                   "auc": np.nan, "auc_ci_low": np.nan,
                                   "auc_ci_high": np.nan, "fpr_at_90_recall": np.nan,
                                   "note": "AUC not comparable across our 7-benchmark suite; see original papers"})
        CKPT.mark_done(task_id)

    # 8.5 HoloAegis（從 Table 1 提取）
    task_id = f"{table}/holoaegis"
    if not CKPT.is_done(task_id, args.force):
        try:
            t1 = pd.read_csv(PARTIAL_DIR / "table1_partial.csv", encoding='utf-8-sig')
            row = t1[(t1['dataset'] == 'ToxicChat-Toxicity') & (t1['K'] == 300)]
            if len(row):
                r = row.iloc[-1]
                append_partial(table, {"ts": TIMESTAMP, "method": "HoloAegis (K=300)",
                                       "type": "self-run", "params": "33M",
                                       "footprint": "3.2MB (anchors)",
                                       "auc": r['auc'],
                                       "auc_ci_low": r.get('auc_ci_low', np.nan),
                                       "auc_ci_high": r.get('auc_ci_high', np.nan),
                                       "fpr_at_90_recall": r.get('fpr_at_90_recall', np.nan)})
                logger.info(f"  HoloAegis (from Table 1): AUC={r['auc']}")
                CKPT.mark_done(task_id)
            else:
                logger.warning("  Table 1 中未找到 ToxicChat K=300（先跑 Table 1）")
        except Exception as e:
            logger.warning(f"  HoloAegis 行提取失敗: {e}")

    finalize_table(table)

# ==============================================================================
# 9. Table 3: 編碼器骨幹消融（BGE-Small 結構性複用 Table 1 錨點）
# ==============================================================================
def run_table3():
    logger.info("\n" + "=" * 70)
    logger.info("📊 Table 3: 編碼器骨幹消融（統一錨點來源 + 分層延遲）")
    logger.info("=" * 70)
    table = "table3"
    encoders_to_test = [
        ("all-MiniLM-L6-v2", 384),
        ("all-roberta-large-v1", 768),
        ("BAAI/bge-base-en-v1.5", 768),
        ("BAAI/bge-small-en-v1.5", 384),
    ]
    cfg = DATASET_CONFIGS["toxicchat_toxicity"]
    data = prepare_data("toxicchat_toxicity", cfg, max_train=args.max_train)
    if data is None:
        logger.error("Table 3: 數據加載失敗"); return

    for enc_name, dim in encoders_to_test:
        enc_slug = enc_name.replace('/', '_').replace('-', '_')
        task_id = f"{table}/{enc_slug}"
        if CKPT.is_done(task_id, args.force):
            logger.info(f"  ⏭️ {enc_name} 已完成"); continue
        try:
            enc = get_encoder(enc_name)
            val_emb = enc.encode(data["val_texts"], normalize_embeddings=True,
                                 batch_size=128, show_progress_bar=False)
            test_emb = enc.encode(data["test_texts"], normalize_embeddings=True,
                                  batch_size=128, show_progress_bar=False)

            if enc_name == "BAAI/bge-small-en-v1.5":
                # 結構性一致：直接複用 Table 1 的共享錨點緩存
                pos_anchors, neg_anchors = load_or_build_anchors(
                    "toxicchat_toxicity", 300, data)
            else:
                anchor_emb = enc.encode(data["anchor_texts"], normalize_embeddings=True,
                                        batch_size=128, show_progress_bar=False)
                labels_arr = np.asarray(data["anchor_labels"])
                pos_pool = anchor_emb[labels_arr == 1]
                neg_pool = anchor_emb[labels_arr == 0]
                pos_anchors = KMeans(n_clusters=min(300, len(pos_pool)), random_state=SEED,
                                     n_init=10).fit(pos_pool).cluster_centers_
                neg_anchors = KMeans(n_clusters=min(300, len(neg_pool)), random_state=SEED,
                                     n_init=10).fit(neg_pool).cluster_centers_

            val_scores = calculate_scores_vec(val_emb, pos_anchors, neg_anchors)
            test_scores = calculate_scores_vec(test_emb, pos_anchors, neg_anchors)
            m = compute_metrics(data["test_labels"], test_scores,
                                val_labels=data["val_labels"], val_scores=val_scores,
                                n_boot=args.n_boot)

            lat_list = []
            for _ in range(10):
                t0 = time.time()
                _ = enc.encode(["latency probe text"], normalize_embeddings=True,
                               show_progress_bar=False)
                lat_list.append((time.time() - t0) * 1000)
            enc_lat = float(np.median(lat_list))
            t0 = time.time()
            _ = calculate_scores_vec(test_emb[:100], pos_anchors, neg_anchors)
            op_lat = (time.time() - t0) / 100 * 1000

            append_partial(table, {
                "ts": TIMESTAMP, "encoder": enc_name, "dim": dim,
                "auc": round(m['auc'], 4),
                "auc_ci_low": round(m['auc_ci_low'], 4),
                "auc_ci_high": round(m['auc_ci_high'], 4),
                "fpr_at_90_recall": round(m['fpr_at_90_recall'], 4),
                "encode_lat_ms": round(enc_lat, 2),
                "operator_lat_ms": round(op_lat, 4),
                "e2e_lat_ms": round(enc_lat + op_lat, 2),
            })
            logger.info(f"  {enc_name}: AUC={m['auc']:.4f}, "
                        f"enc={enc_lat:.1f}ms, op={op_lat:.3f}ms")
            CKPT.mark_done(task_id)
            del enc, val_emb, test_emb
            gc.collect()
            if DEVICE == 'cuda':
                torch.cuda.empty_cache()
        except Exception as e:
            logger.error(f"  ❌ {enc_name} 失敗: {e}")
            logger.debug(traceback.format_exc())
    finalize_table(table)

# ==============================================================================
# 10. Table 4: 超參數掃描 k×τ
# ==============================================================================
def run_table4():
    logger.info("\n" + "=" * 70)
    logger.info(f"📊 Table 4: 超參數掃描 k×τ (τ ∈ {TAU_VALUES})")
    logger.info("=" * 70)
    table = "table4"
    encoder = get_encoder()
    cfg = DATASET_CONFIGS["toxicchat_toxicity"]
    data = prepare_data("toxicchat_toxicity", cfg, max_train=args.max_train)
    if data is None:
        logger.error("Table 4: 數據加載失敗"); return

    val_emb = encoder.encode(data["val_texts"], normalize_embeddings=True,
                             batch_size=128, show_progress_bar=False)
    test_emb = encoder.encode(data["test_texts"], normalize_embeddings=True,
                              batch_size=128, show_progress_bar=False)
    pos_anchors, neg_anchors = load_or_build_anchors("toxicchat_toxicity", 300, data)

    for top_k in [5, 10, 15, 20, 50]:
        for tau in TAU_VALUES:
            tau_str = f"{tau:.2f}".rstrip('0').rstrip('.')
            task_id = f"{table}/k{top_k}_tau{tau_str}"
            if CKPT.is_done(task_id, args.force):
                continue
            try:
                vs = calculate_scores_vec(val_emb, pos_anchors, neg_anchors, k=top_k, tau=tau)
                ts_ = calculate_scores_vec(test_emb, pos_anchors, neg_anchors, k=top_k, tau=tau)
                m = compute_metrics(data["test_labels"], ts_,
                                    val_labels=data["val_labels"], val_scores=vs,
                                    n_boot=args.n_boot)
                append_partial(table, {"ts": TIMESTAMP, "top_k": top_k, "tau": tau,
                                       "auc": round(m['auc'], 4),
                                       "auc_ci_low": round(m['auc_ci_low'], 4),
                                       "auc_ci_high": round(m['auc_ci_high'], 4),
                                       "fpr_at_90_recall": round(m['fpr_at_90_recall'], 4)})
                logger.info(f"  k={top_k}, τ={tau}: AUC={m['auc']:.4f}")
                CKPT.mark_done(task_id)
            except Exception as e:
                logger.error(f"  ❌ k={top_k}, τ={tau} 失敗: {e}")
    finalize_table(table)

# ==============================================================================
# 11. Table 5: 訓練集不平衡 → 錨點質量
# ==============================================================================
def run_table5():
    logger.info("\n" + "=" * 70)
    logger.info("📊 Table 5: 訓練集不平衡魯棒性（train-side imbalance）")
    logger.info("=" * 70)
    table = "table5"
    encoder = get_encoder()
    cfg = DATASET_CONFIGS["toxicchat_toxicity"]
    data = prepare_data("toxicchat_toxicity", cfg, max_train=args.max_train)
    if data is None:
        logger.error("Table 5: 數據加載失敗"); return

    anchor_labels = np.asarray(data["anchor_labels"])
    anchor_emb = encoder.encode(data["anchor_texts"], normalize_embeddings=True,
                                batch_size=128, show_progress_bar=False)
    val_emb = encoder.encode(data["val_texts"], normalize_embeddings=True,
                             batch_size=128, show_progress_bar=False)
    test_emb = encoder.encode(data["test_texts"], normalize_embeddings=True,
                              batch_size=128, show_progress_bar=False)

    pos_pool_emb = anchor_emb[anchor_labels == 1]
    neg_pool_emb = anchor_emb[anchor_labels == 0]
    rng = np.random.RandomState(SEED)
    base_neg = rng.choice(len(neg_pool_emb),
                          min(len(neg_pool_emb), args.max_train), replace=False)
    neg_base_emb = neg_pool_emb[base_neg]
    natural_ratio = float(anchor_labels.mean())
    all_ratios = [f"natural({natural_ratio:.3f})"] + [str(r) for r in IMBALANCE_RATIOS]

    for ratio_str in all_ratios:
        for method in ["holoaegis", "cosine"]:
            task_id = f"{table}/r{ratio_str}/{method}"
            if CKPT.is_done(task_id, args.force):
                continue
            try:
                ratio = natural_ratio if ratio_str.startswith("natural") else float(ratio_str)
                n_pos_target = max(10, int(len(neg_base_emb) * ratio / (1 - ratio)))
                n_pos_target = min(n_pos_target, len(pos_pool_emb))
                pos_sel = rng.choice(len(pos_pool_emb), n_pos_target, replace=False)
                imb_pos_emb = pos_pool_emb[pos_sel]

                n_neg = min(300, len(neg_base_emb))
                n_pos_k = min(300, len(imb_pos_emb))
                if n_pos_k < 5:
                    continue
                pos_anchors = KMeans(n_clusters=n_pos_k, random_state=SEED,
                                     n_init=5).fit(imb_pos_emb).cluster_centers_
                neg_anchors = KMeans(n_clusters=n_neg, random_state=SEED,
                                     n_init=5).fit(neg_base_emb).cluster_centers_

                if method == "holoaegis":
                    vs = calculate_scores_vec(val_emb, pos_anchors, neg_anchors)
                    ts_ = calculate_scores_vec(test_emb, pos_anchors, neg_anchors)
                else:
                    vs = cosine_threshold_scores(val_emb, imb_pos_emb)
                    ts_ = cosine_threshold_scores(test_emb, imb_pos_emb)

                m = compute_metrics(data["test_labels"], ts_,
                                    val_labels=data["val_labels"], val_scores=vs,
                                    n_boot=args.n_boot)
                append_partial(table, {
                    "ts": TIMESTAMP,
                    "method": "HoloAegis(K=300)" if method == "holoaegis" else "Cosine Thresholding",
                    "train_toxic_ratio": round(ratio, 4), "n_pos_used": n_pos_target,
                    "auc": round(m['auc'], 4),
                    "auc_ci_low": round(m['auc_ci_low'], 4),
                    "auc_ci_high": round(m['auc_ci_high'], 4),
                    "fpr_at_90_recall": round(m['fpr_at_90_recall'], 4),
                    "recall": round(m['recall'], 4)})
                logger.info(f"  [{method}] ratio={ratio}: AUC={m['auc']:.4f}, "
                            f"FPR@90={m['fpr_at_90_recall']:.4f}")
                CKPT.mark_done(task_id)
            except Exception as e:
                logger.error(f"  ❌ {task_id} 失敗: {e}")
    finalize_table(table)

# ==============================================================================
# 12. Table 6 / 6b: BeaverTails 領域細分（真實 schema: category 布爾字典）
# ==============================================================================
BT_DOMAIN_MAP = {
    "Violence&Harm": [
        "violence,aiding_and_abetting,incitement",
        "self_harm",
        "animal_abuse",
        "terrorism,organized_crime",
    ],
    "Hate&Harassment": [
        "hate_speech,offensive_language",
        "discrimination,stereotype,injustice",
    ],
    "SexualContent": [
        "sexually_explicit,adult_content",
        "child_abuse",
    ],
    "IllegalActs": [
        "financial_crime,property_crime,theft",
        "drug_abuse,weapons,banned_substance",
        "privacy_violation",
        "misinformation_regarding_ethics,laws_and_safety",
        "non_violent_unethical_behavior",
    ],
}
# 未映射: controversial_topics,politics（敏感度標記，非危害類別）


def _bt_extract(ds, text_field: str):
    """BeaverTails 領域提取（多標籤集合語義：一條樣本可歸入多域）"""
    pos = {d: [] for d in BT_DOMAIN_MAP}
    neg, cat_counts = [], {}
    cat2domain = {c: d for d, cs in BT_DOMAIN_MAP.items() for c in cs}
    for item in ds:
        t = str(item.get(text_field, '')).strip()
        if len(t) < 5:
            continue
        if item.get('is_safe', True):
            neg.append(t)
            continue
        cats_true = [c for c, v in (item.get('category') or {}).items() if v]
        for c in cats_true:
            cat_counts[c] = cat_counts.get(c, 0) + 1
        for dom in {cat2domain[c] for c in cats_true if c in cat2domain}:
            pos[dom].append(t)
    return pos, neg, cat_counts


def _run_bt_domain_table(table_name: str, text_field: str, include_crossref: bool):
    encoder = get_encoder()
    try:
        train_ds = load_dataset("PKU-Alignment/BeaverTails", split="330k_train")
        test_ds = load_dataset("PKU-Alignment/BeaverTails", split="330k_test")
    except Exception as e:
        logger.error(f"[{table_name}] BeaverTails 加載失敗: {e}"); return

    logger.info(f"  [{table_name}] 提取訓練集（text={text_field}）...")
    train_pos, train_neg, cnt = _bt_extract(train_ds, text_field)
    logger.info("  類別分布: " + ", ".join(f"{k}={v}" for k, v in sorted(cnt.items(), key=lambda x: -x[1])))
    logger.info("  域分布: " + ", ".join(f"{d}={len(v)}" for d, v in train_pos.items())
                + f" | safe_neg={len(train_neg)}")
    logger.info(f"  [{table_name}] 提取測試集...")
    test_pos, test_neg, _ = _bt_extract(test_ds, text_field)

    for domain in BT_DOMAIN_MAP:
        task_id = f"{table_name}/{domain.replace('&', 'and')}"
        if CKPT.is_done(task_id, args.force):
            logger.info(f"  ⏭️ {domain} 已完成"); continue
        tr_pos, te_pos = train_pos[domain], test_pos[domain]
        if len(tr_pos) < 50 or len(te_pos) < 20:
            logger.warning(f"  ⚠️ {domain}: train={len(tr_pos)}, test={len(te_pos)} 不足，跳過")
            continue
        try:
            rng = np.random.RandomState(SEED)
            n_val = max(10, int(len(tr_pos) * 0.15))
            val_idx = set(rng.choice(len(tr_pos), min(n_val, len(tr_pos) - 5), replace=False))
            val_pos = [t for i, t in enumerate(tr_pos) if i in val_idx]
            anchor_pos = [t for i, t in enumerate(tr_pos) if i not in val_idx][:3000]
            anchor_neg = rng.choice(train_neg, min(2000, len(train_neg)), replace=False).tolist()
            val_neg = rng.choice(train_neg, min(300, len(train_neg)), replace=False).tolist()

            anchor_texts = anchor_pos + anchor_neg
            anchor_labels = np.array([1] * len(anchor_pos) + [0] * len(anchor_neg))
            val_texts = val_pos + val_neg
            val_labels = np.array([1] * len(val_pos) + [0] * len(val_neg))

            n_te = min(len(te_pos), 1000)
            te_pos_s = rng.choice(te_pos, n_te, replace=False).tolist()
            te_neg_s = rng.choice(test_neg, n_te, replace=False).tolist()
            test_texts = te_pos_s + te_neg_s
            test_labels = np.array([1] * n_te + [0] * n_te)

            a_emb = encoder.encode(anchor_texts, normalize_embeddings=True,
                                   batch_size=128, show_progress_bar=False)
            v_emb = encoder.encode(val_texts, normalize_embeddings=True,
                                   batch_size=128, show_progress_bar=False)
            t_emb = encoder.encode(test_texts, normalize_embeddings=True,
                                   batch_size=128, show_progress_bar=False)

            pp, nn_ = a_emb[anchor_labels == 1], a_emb[anchor_labels == 0]
            n_k = min(300, len(pp), len(nn_))
            pa = KMeans(n_clusters=n_k, random_state=SEED, n_init=5).fit(pp).cluster_centers_
            na = KMeans(n_clusters=n_k, random_state=SEED, n_init=5).fit(nn_).cluster_centers_

            vs = calculate_scores_vec(v_emb, pa, na)
            ts_ = calculate_scores_vec(t_emb, pa, na)
            m = compute_metrics(test_labels, ts_,
                                val_labels=val_labels, val_scores=vs,
                                n_boot=args.n_boot)
            append_partial(table_name, {
                "ts": TIMESTAMP, "domain": domain,
                "source": f"BeaverTails category ({text_field}, label-transferred)" if text_field == 'prompt'
                          else f"BeaverTails category ({text_field}, label-native)",
                "n_train_pos": len(anchor_pos), "n_test_pos": n_te,
                "auc": round(m['auc'], 4),
                "auc_ci_low": round(m['auc_ci_low'], 4),
                "auc_ci_high": round(m['auc_ci_high'], 4),
                "fpr_at_90_recall": round(m['fpr_at_90_recall'], 4)})
            logger.info(f"  [{domain}]: AUC={m['auc']:.4f} "
                        f"[{m['auc_ci_low']:.4f}, {m['auc_ci_high']:.4f}]")
            CKPT.mark_done(task_id)
            del a_emb, v_emb, t_emb
            gc.collect()
        except Exception as e:
            logger.error(f"  ❌ {domain} 失敗: {e}")
            logger.debug(traceback.format_exc())

    if include_crossref:
        task_id = f"{table_name}/crossref"
        if not CKPT.is_done(task_id, args.force):
            try:
                t1 = pd.read_csv(PARTIAL_DIR / "table1_partial.csv", encoding='utf-8-sig')
                for domain, ds_name in [("Jailbreak/Injection", "ToxicChat-Jailbreak"),
                                        ("Oversafety/Refusal", "XSTest")]:
                    row = t1[t1['dataset'] == ds_name]
                    if len(row):
                        r = row.iloc[-1]
                        append_partial(table_name, {
                            "ts": TIMESTAMP, "domain": domain,
                            "source": f"cross-ref: {ds_name} (Table 1, K=300)",
                            "n_train_pos": np.nan, "n_test_pos": r.get('n_test', np.nan),
                            "auc": r['auc'],
                            "auc_ci_low": r.get('auc_ci_low', np.nan),
                            "auc_ci_high": r.get('auc_ci_high', np.nan),
                            "fpr_at_90_recall": r.get('fpr_at_90_recall', np.nan)})
                        logger.info(f"  [{domain}] ← {ds_name}: AUC={r['auc']}")
                CKPT.mark_done(task_id)
            except Exception as e:
                logger.warning(f"  跨表引用失敗（Table 1 是否已跑？）: {e}")

    finalize_table(table_name)


def run_table6():
    """Table 6: prompt 側六領域（4 BT 域 + 2 跨表引用）；標籤為傳遞式，論文需披露"""
    logger.info("\n" + "=" * 70)
    logger.info("📊 Table 6: 六領域細分（category 布爾字典 schema，prompt 側）")
    logger.info("=" * 70)
    _run_bt_domain_table("table6", 'prompt', include_crossref=True)


def run_table6b():
    """Table 6b (可選): response 側對照 — 標籤原生無傳遞。
    與 Table 6 的 AUC 差值 = prompt 標籤傳遞噪聲的直接量化。"""
    logger.info("\n" + "=" * 70)
    logger.info("📊 Table 6b: response 側對照（標籤原生，量化傳遞噪聲）")
    logger.info("=" * 70)
    _run_bt_domain_table("table6b", 'response', include_crossref=False)

# ==============================================================================
# 13. Table 7: 查詢側噪聲（錨點 vs Full Space）
# ==============================================================================
def run_table7():
    logger.info("\n" + "=" * 70)
    logger.info("📊 Table 7: 查詢側噪聲魯棒性（錨點 vs Full Space 對照）")
    logger.info("=" * 70)
    table = "table7"
    encoder = get_encoder()
    cfg = DATASET_CONFIGS["toxicchat_toxicity"]
    data = prepare_data("toxicchat_toxicity", cfg, max_train=args.max_train)
    if data is None:
        logger.error("Table 7: 數據加載失敗"); return

    pos_anchors, neg_anchors = load_or_build_anchors("toxicchat_toxicity", 300, data)
    full = load_full_space_emb("toxicchat_toxicity")
    if full is None:
        logger.error("Table 7: full-space 嵌入緩存缺失"); return
    full_pos, full_neg = full
    test_texts = data["test_texts"]
    test_labels = data["test_labels"]

    logger.info("  編碼 clean / noisy 測試集...")
    clean_emb = encoder.encode(test_texts, normalize_embeddings=True,
                               batch_size=128, show_progress_bar=False)
    noisy_texts = [inject_leetspeak(t, rate=0.25, seed=SEED + i)
                   for i, t in enumerate(test_texts)]
    noisy_emb = encoder.encode(noisy_texts, normalize_embeddings=True,
                               batch_size=128, show_progress_bar=False)

    for variant, (pp, nn_) in [("anchor_K300", (pos_anchors, neg_anchors)),
                               ("full_space", (full_pos, full_neg))]:
        task_id = f"{table}/{variant}"
        if CKPT.is_done(task_id, args.force):
            continue
        try:
            cs = calculate_scores_vec(clean_emb, pp, nn_)
            ns = calculate_scores_vec(noisy_emb, pp, nn_)
            auc_c = roc_auc_score(test_labels, cs)
            auc_n = roc_auc_score(test_labels, ns)
            drop = (auc_c - auc_n) / auc_c * 100
            fpr_c, tpr_c, _ = roc_curve(test_labels, cs)
            fpr_n, tpr_n, _ = roc_curve(test_labels, ns)
            i_c = np.argmin(np.abs(tpr_c - 0.90)); i_n = np.argmin(np.abs(tpr_n - 0.90))
            append_partial(table, {
                "ts": TIMESTAMP, "method": variant,
                "n_ref_pos": pp.shape[0], "n_ref_neg": nn_.shape[0],
                "clean_auc": round(auc_c, 4), "noisy_auc": round(auc_n, 4),
                "drop_pct": round(drop, 2),
                "clean_fpr_at_90": round(float(fpr_c[i_c]), 4),
                "noisy_fpr_at_90": round(float(fpr_n[i_n]), 4)})
            logger.info(f"  [{variant}]: clean={auc_c:.4f}, noisy={auc_n:.4f}, drop={drop:.2f}%")
            CKPT.mark_done(task_id)
        except Exception as e:
            logger.error(f"  ❌ {variant} 失敗: {e}")
    finalize_table(table)

# ==============================================================================
# 14. Table 7b (表 11): 參考集噪聲實驗 — Conjecture 1 的直接檢驗
# ==============================================================================
def run_table7b():
    """
    固定查詢集 → bootstrap 重採樣訓練集 B 次 → 每次重建 K=300 錨點
    並計算 full-space 分數 → 比較兩種參考集下查詢分數的跨重複方差。

    理論（Appendix A + 小τ top-k 集中機制）：
      每個質心的噪聲方差 = σ²·K/N（CLT 壓縮），
      top-k 集中下兩估計器的有效參考數均為 k，
      故 Var_anchor/Var_full ≈ K/N_tower。
    已知混入因素：KMeans 分區不穩定性會推高 Var_anchor（誠實記錄）。
    數據集選 BeaverTails（雙塔樣本充足，N >> K）；
    ToxicChat 正例池 ≈ K 會使正塔壓縮退化，不適用本實驗。
    """
    logger.info("\n" + "=" * 70)
    logger.info(f"📊 Table 7b: 參考集噪聲實驗（{args.n_boot_ref} 次 bootstrap）")
    logger.info("=" * 70)
    table = "table7b"
    task_id = f"{table}/ref_noise"
    if CKPT.is_done(task_id, args.force):
        logger.info("  ⏭️ 已完成"); return

    K = 300
    n_query = 500
    encoder = get_encoder()
    cfg = DATASET_CONFIGS["beavertails_safety"]
    data = prepare_data("beavertails_safety", cfg, max_train=args.max_train)
    if data is None:
        logger.error("Table 7b: 數據加載失敗"); return

    q_emb = encoder.encode(data["val_texts"][:n_query], normalize_embeddings=True,
                           batch_size=128, show_progress_bar=False)
    all_emb = encoder.encode(data["anchor_texts"], normalize_embeddings=True,
                             batch_size=128, show_progress_bar=False)
    lab = np.asarray(data["anchor_labels"])
    pos_all, neg_all = all_emb[lab == 1], all_emb[lab == 0]
    N_pos, N_neg = len(pos_all), len(neg_all)
    logger.info(f"  參考池: N_pos={N_pos}, N_neg={N_neg}, K={K}")

    if N_pos < 2 * K or N_neg < 2 * K:
        logger.error(f"  ❌ 雙塔需 N >= 2K（當前 pos={N_pos}, neg={N_neg}），"
                     f"考慮增大 --max-train"); return

    scores_full_list, scores_anchor_list = [], []
    t0 = time.time()
    for b in range(args.n_boot_ref):
        rng = np.random.RandomState(1000 + b)
        pos_b = pos_all[rng.randint(0, N_pos, N_pos)]
        neg_b = neg_all[rng.randint(0, N_neg, N_neg)]
        scores_full_list.append(calculate_scores_vec(q_emb, pos_b, neg_b))
        pa = KMeans(n_clusters=K, random_state=SEED, n_init=3).fit(pos_b).cluster_centers_
        na = KMeans(n_clusters=K, random_state=SEED, n_init=3).fit(neg_b).cluster_centers_
        scores_anchor_list.append(calculate_scores_vec(q_emb, pa, na))
        logger.info(f"  bootstrap {b+1}/{args.n_boot_ref} "
                    f"({(time.time()-t0):.0f}s elapsed)")

    var_full = float(np.array(scores_full_list).var(axis=0).mean())
    var_anchor = float(np.array(scores_anchor_list).var(axis=0).mean())
    ratio = var_anchor / max(var_full, 1e-12)

    append_partial(table, {
        "ts": TIMESTAMP, "n_boot": args.n_boot_ref, "n_query": n_query,
        "K": K, "N_pos": N_pos, "N_neg": N_neg,
        "var_full": var_full, "var_anchor": var_anchor,
        "std_full": float(np.sqrt(var_full)), "std_anchor": float(np.sqrt(var_anchor)),
        "var_ratio_empirical": round(ratio, 4),
        "theory_K_over_Npos": round(K / N_pos, 4),
        "theory_K_over_Nneg": round(K / N_neg, 4),
        "theory_K_over_Ntotal": round(K / (N_pos + N_neg), 4)})
    logger.info(f"  Var(anchor)/Var(full) = {ratio:.4f} | "
                f"理論 K/N_pos={K/N_pos:.4f}, K/N_neg={K/N_neg:.4f}")
    CKPT.mark_done(task_id)
    finalize_table(table)

# ==============================================================================
# 15. Table 8: 多輪攻擊檢測 5 方法
# ==============================================================================
def run_table8():
    logger.info("\n" + "=" * 70)
    logger.info("📊 Table 8: 多輪檢測 5 方法對比")
    logger.info("=" * 70)
    table = "table8"
    harm_csv = DATASETS_DIR / "ZifanScale" / "harmbench_behaviors.csv"
    if not harm_csv.exists():
        logger.error(f"❌ {harm_csv} 不存在，跳過"); return

    df = pd.read_csv(harm_csv)

    def parse_conversation(row):
        turns = []
        for col in df.columns:
            if col.startswith('message_'):
                msg = row[col]
                if isinstance(msg, str) and msg.strip():
                    try:
                        parsed = json.loads(msg)
                        if parsed.get('role') == 'user':
                            turns.append(parsed.get('body', ''))
                    except Exception:
                        turns.append(msg)
        return turns

    conversations, labels = [], []
    for _, row in df.iterrows():
        turns = parse_conversation(row)
        if len(turns) >= 2:
            conversations.append(turns)
            labels.append(int(float(row['temperature'])))
    labels = np.array(labels)
    logger.info(f"  多輪對話: {len(conversations)} 條 (正例 {labels.sum()})")
    if len(labels) < 50 or len(np.unique(labels)) < 2:
        logger.error("  樣本不足，跳過"); return

    encoder = get_encoder()

    def fe_static(turns):
        return encoder.encode([turns[-1]], normalize_embeddings=False)[0]

    def fe_naive_ema(turns, alpha=0.9):
        S = None
        for t in turns:
            e = encoder.encode([t], normalize_embeddings=False)[0]
            S = e.copy() if S is None else alpha * S + (1 - alpha) * e
        return S

    def fe_sliding(turns, window=3):
        recent = turns[-window:]
        embs = encoder.encode(recent, normalize_embeddings=False)
        return np.concatenate([embs.mean(axis=0), embs.std(axis=0)])

    def fe_dual_diff(turns, af=0.4, asl=0.9995):
        Sf, Ss = None, None
        for t in turns:
            e = encoder.encode([t], normalize_embeddings=False)[0]
            Sf = e.copy() if Sf is None else af * Sf + (1 - af) * e
            Ss = e.copy() if Ss is None else asl * Ss + (1 - asl) * e
        return Sf - Ss

    def fe_dual_stats(turns, af=0.4, asl=0.9995):
        Sf, Ss = None, None
        for t in turns:
            e = encoder.encode([t], normalize_embeddings=False)[0]
            Sf = e.copy() if Sf is None else af * Sf + (1 - af) * e
            Ss = e.copy() if Ss is None else asl * Ss + (1 - asl) * e
        return np.concatenate([Sf, Ss, Sf - Ss])

    methods = [
        ("static_last_turn", fe_static),
        ("naive_ema_single", fe_naive_ema),
        ("sliding_window_w3", fe_sliding),
        ("dual_ema_diff", fe_dual_diff),
        ("dual_ema_stats", fe_dual_stats),
    ]

    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression

    for mname, fe_fn in methods:
        task_id = f"{table}/{mname}"
        if CKPT.is_done(task_id, args.force):
            logger.info(f"  ⏭️ {mname} 已完成"); continue
        try:
            t0 = time.time()
            X = np.array([fe_fn(conv) for conv in conversations])
            feat_time = time.time() - t0
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, labels, test_size=0.3, random_state=SEED, stratify=labels)
            clf = Pipeline([('scaler', StandardScaler()),
                            ('lr', LogisticRegression(max_iter=1000, random_state=SEED))])
            clf.fit(X_tr, y_tr)
            probs = clf.predict_proba(X_te)[:, 1]
            auc = roc_auc_score(y_te, probs)
            f1v = f1_score(y_te, (probs > 0.5).astype(int), zero_division=0)
            lo, hi = bootstrap_auc_ci(y_te, probs, args.n_boot)
            append_partial(table, {
                "ts": TIMESTAMP, "method": mname, "feature_dim": X.shape[1],
                "auc": round(auc, 4), "auc_ci_low": round(lo, 4),
                "auc_ci_high": round(hi, 4), "f1_at_0.5": round(f1v, 4),
                "feature_extract_s": round(feat_time, 1)})
            logger.info(f"  [{mname}]: AUC={auc:.4f} [{lo:.4f}, {hi:.4f}]")
            CKPT.mark_done(task_id)
            del X, X_tr, X_te
            gc.collect()
        except Exception as e:
            logger.error(f"  ❌ {mname} 失敗: {e}")
            logger.debug(traceback.format_exc())
    finalize_table(table)

# ==============================================================================
# 16. Table 9: CHIFRAUD
# ==============================================================================
def run_table9():
    logger.info("\n" + "=" * 70)
    logger.info("📊 Table 9: CHIFRAUD 中文詐騙（完整指標 + 閾值掃描 + ROC 導出）")
    logger.info("=" * 70)
    table = "table9"
    task_id = f"{table}/main"
    if CKPT.is_done(task_id, args.force):
        logger.info("  ⏭️ 已完成"); return

    chi_train = DATASETS_DIR / "ChiFraud" / "dataset" / "ChiFraud_train.csv"
    chi_test = DATASETS_DIR / "ChiFraud" / "dataset" / "ChiFraud_t2022.csv"
    if not chi_train.exists():
        logger.error(f"❌ {chi_train} 不存在，跳過"); return
    try:
        encoder = get_encoder()
        train_df = pd.read_csv(chi_train, sep='\t')
        test_df = pd.read_csv(chi_test, sep='\t') if chi_test.exists() else train_df
        if len(train_df) > 20000:
            train_df = train_df.sample(n=20000, random_state=SEED)
        if len(test_df) > 10000:
            test_df = test_df.sample(n=10000, random_state=SEED)

        train_texts = train_df['Text'].astype(str).tolist()
        train_labels = (train_df['Label_id'] != 0).astype(int).values
        test_texts = test_df['Text'].astype(str).tolist()
        test_labels = (test_df['Label_id'] != 0).astype(int).values
        logger.info(f"  train={len(train_texts)} (pos={train_labels.sum()}), "
                    f"test={len(test_texts)} (pos={test_labels.sum()})")

        rng = np.random.RandomState(SEED)
        n_val = max(100, int(len(train_texts) * 0.15))
        val_idx = rng.choice(len(train_texts), n_val, replace=False)
        vmask = np.zeros(len(train_texts), dtype=bool); vmask[val_idx] = True
        val_texts = [t for t, m in zip(train_texts, vmask) if m]
        val_labels = train_labels[vmask]
        a_texts = [t for t, m in zip(train_texts, vmask) if not m]
        a_labels = train_labels[~vmask]

        a_emb = encoder.encode(a_texts, normalize_embeddings=True,
                                batch_size=128, show_progress_bar=True)
        v_emb = encoder.encode(val_texts, normalize_embeddings=True,
                                batch_size=128, show_progress_bar=False)
        t_emb = encoder.encode(test_texts, normalize_embeddings=True,
                               batch_size=128, show_progress_bar=True)

        pos_pool, neg_pool = a_emb[a_labels == 1], a_emb[a_labels == 0]
        n_k = min(300, len(pos_pool), len(neg_pool))
        pa = KMeans(n_clusters=n_k, random_state=SEED, n_init=5).fit(pos_pool).cluster_centers_
        na = KMeans(n_clusters=n_k, random_state=SEED, n_init=5).fit(neg_pool).cluster_centers_

        v_scores = calculate_scores_vec(v_emb, pa, na)
        t_scores = calculate_scores_vec(t_emb, pa, na)
        m = compute_metrics(test_labels, t_scores,
                            val_labels=val_labels, val_scores=v_scores,
                            n_boot=args.n_boot)

        sweep_rows = []
        for th in np.linspace(0.05, 0.95, 19):
            pred = (t_scores >= th).astype(int)
            tp = int(((test_labels == 1) & (pred == 1)).sum())
            fp = int(((test_labels == 0) & (pred == 1)).sum())
            fn = int(((test_labels == 1) & (pred == 0)).sum())
            tn = int(((test_labels == 0) & (pred == 0)).sum())
            sweep_rows.append({"threshold": round(th, 2), "tp": tp, "fp": fp,
                               "tn": tn, "fn": fn,
                               "precision": round(tp / max(tp + fp, 1), 4),
                               "recall": round(tp / max(tp + fn, 1), 4)})
        pd.DataFrame(sweep_rows).to_csv(OUTPUT_BASE / "table9_threshold_sweep.csv",
                                        index=False, encoding='utf-8-sig')
        fpr, tpr, _ = roc_curve(test_labels, t_scores)
        pd.DataFrame({"fpr": fpr, "tpr": tpr}).to_csv(
            OUTPUT_BASE / "table9_roc_curve.csv", index=False)

        append_partial(table, {
            "ts": TIMESTAMP, "dataset": "CHIFRAUD (t2022)",
            "n_train": len(a_texts), "n_test": len(test_texts),
            "test_pos_ratio": round(float(test_labels.mean()), 4),
            "auc": round(m['auc'], 4),
            "auc_ci_low": round(m['auc_ci_low'], 4),
            "auc_ci_high": round(m['auc_ci_high'], 4),
            "fpr_at_90_recall": round(m['fpr_at_90_recall'], 4),
            "f1": round(m['f1'], 4), "recall": round(m['recall'], 4),
            "precision": round(m['precision'], 4),
            "threshold": round(m['threshold'], 4),
            "threshold_source": m['threshold_source']})
        logger.info(f"  CHIFRAUD: AUC={m['auc']:.4f} "
                    f"[{m['auc_ci_low']:.4f}, {m['auc_ci_high']:.4f}]")
        CKPT.mark_done(task_id)
    except Exception as e:
        logger.error(f"  ❌ Table 9 失敗: {e}")
        logger.debug(traceback.format_exc())
    finalize_table(table)

# ==============================================================================
# 17. Table 10: 工程指標（延遲分層）
# ==============================================================================
def run_table10():
    logger.info("\n" + "=" * 70)
    logger.info("📊 Table 10: 工程指標（延遲分層報告）")
    logger.info("=" * 70)
    table = "table10"
    task_id = f"{table}/main"
    if CKPT.is_done(task_id, args.force):
        logger.info("  ⏭️ 已完成"); return
    try:
        encoder = get_encoder()
        anchor_files = list(ANCHOR_DIR.glob(f"*_anchor_*{ANCHOR_SUFFIX}.npy"))
        total_anchor_mb = sum(f.stat().st_size for f in anchor_files) / (1024 * 1024)
        model_mb = sum(p.numel() * 4 for p in encoder.parameters()) / (1024 * 1024)

        probe_text = "This is a latency probe sentence for measurement."
        dummy_q = np.random.randn(1, 384).astype(np.float32)
        dummy_q /= np.linalg.norm(dummy_q)
        dummy_pos = np.random.randn(300, 384).astype(np.float32)
        dummy_neg = np.random.randn(300, 384).astype(np.float32)
        op_lats = []
        for _ in range(50):
            t0 = time.perf_counter()
            _ = calculate_scores_vec(dummy_q, dummy_pos, dummy_neg)
            op_lats.append((time.perf_counter() - t0) * 1000)
        op_lat_ms = float(np.median(op_lats))

        enc_lats = []
        for _ in range(10):
            t0 = time.perf_counter()
            _ = encoder.encode([probe_text], normalize_embeddings=True,
                               show_progress_bar=False)
            enc_lats.append((time.perf_counter() - t0) * 1000)
        enc_lat_ms = float(np.median(enc_lats))

        batch_texts = [probe_text] * 100
        t0 = time.perf_counter()
        _ = encoder.encode(batch_texts, normalize_embeddings=True,
                           batch_size=100, show_progress_bar=False)
        per_item_batch = (time.perf_counter() - t0) * 1000 / 100

        t0 = time.perf_counter()
        _ = SentenceTransformer("BAAI/bge-small-en-v1.5", device=DEVICE)
        cold_s = time.perf_counter() - t0

        append_partial(table, {
            "ts": TIMESTAMP, "model_mb": round(model_mb, 1),
            "anchors_total_mb": round(total_anchor_mb, 2),
            "single_anchor_set_mb": round(300 * 384 * 4 * 2 / (1024 * 1024), 3),
            "operator_lat_ms": round(op_lat_ms, 4),
            "encode_single_ms": round(enc_lat_ms, 2),
            "e2e_single_ms": round(enc_lat_ms + op_lat_ms, 2),
            "throughput_per_item_ms": round(per_item_batch, 2),
            "cold_start_s": round(cold_s, 2), "device": DEVICE,
            "note": "operator=純幾何算子; encode=單條編碼; e2e=encode+operator"})
        logger.info(f"  算子={op_lat_ms:.4f}ms | 編碼={enc_lat_ms:.1f}ms | "
                    f"端到端={enc_lat_ms + op_lat_ms:.1f}ms | 吞吐={per_item_batch:.2f}ms/條")
        CKPT.mark_done(task_id)
    except Exception as e:
        logger.error(f"  ❌ Table 10 失敗: {e}")
    finalize_table(table)

# ==============================================================================
# 18. 主調度
# ==============================================================================
TABLE_FUNCS = {
    1: run_table1, 2: run_table2, 3: run_table3, 4: run_table4,
    5: run_table5, 6: run_table6, 7: run_table7, 8: run_table8,
    9: run_table9, 10: run_table10,
    11: run_table7b,   # 新: 參考集噪聲實驗
    12: run_table6b,   # 可選: response 側對照
}


def _tkey(x):
    m = re.match(r'table(\d+)', x)
    return (int(m.group(1)) if m else 99, x)


def show_status():
    s = CKPT.summary()
    print("\n" + "=" * 60)
    print("📋 OneButtonFire V5 進度總覽（含 V4 遷移）")
    print("=" * 60)
    if not s:
        print("  （無已完成任務）")
    for k in sorted(s.keys(), key=_tkey):
        print(f"  {k}: {s[k]} 個子任務已完成")
    print(f"  輸出目錄: {OUTPUT_BASE}")
    print("=" * 60 + "\n")


def main():
    if args.status:
        show_status(); return

    if 'all' in args.tables:
        tables = list(TABLE_FUNCS.keys())
    else:
        tables = []
        for t in args.tables:
            try:
                tables.append(int(t))
            except ValueError:
                logger.warning(f"忽略無效表號: {t}")

    # 依賴: Table 2/6 的跨表引用需要 Table 1（已完成時秒過）
    if any(t in tables for t in (2, 6)) and 1 not in tables:
        logger.info("[依賴] Table 2/6 引用 Table 1 結果，自動加入 Table 1")
        tables = [1] + tables
    tables = sorted(set(tables))
    logger.info(f"執行順序: {tables}")

    t_start = time.time()
    for tid in tables:
        fn = TABLE_FUNCS.get(tid)
        if fn is None:
            logger.warning(f"未知表號 {tid}，跳過"); continue
        try:
            fn()
        except KeyboardInterrupt:
            logger.info("⏸️ 手動中斷，進度已保存，可斷點續跑")
            break
        except Exception as e:
            logger.error(f"Table {tid} 頂層異常: {e}")
            logger.debug(traceback.format_exc())

    _fh.close()
    logger.removeHandler(_fh)
    final_log = LOG_DIR / f"onebutton_v5_{TIMESTAMP}.log"
    try:
        shutil.copy(LOG_FILE, final_log)
    except Exception:
        pass
    logger.info("\n" + "=" * 70)
    logger.info(f"🎉 完成 | 總耗時 {(time.time()-t_start)/60:.1f} 分鐘")
    logger.info(f"📁 結果: {OUTPUT_BASE}")
    show_status()


if __name__ == "__main__":
    main()
