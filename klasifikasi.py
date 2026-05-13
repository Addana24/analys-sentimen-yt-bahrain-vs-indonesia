"""
=============================================================
KLASIFIKASI SENTIMEN KOMENTAR YOUTUBE - IMPROVED VERSION
Timnas Indonesia vs Bahrain
Metode: SVM + TF-IDF dengan GridSearchCV & Feature Engineering
=============================================================
Improvement dari versi sebelumnya:
  1. Preprocessing lebih lengkap (normalisasi slang, negasi, dll)
  2. Feature engineering tambahan (panjang teks, jumlah tanda seru, dll)
  3. GridSearchCV untuk hyperparameter tuning otomatis
  4. SMOTE untuk handle data imbalanced
  5. Voting Ensemble (SVM + LogReg + NaiveBayes)
  6. Threshold tuning per kelas
  7. Stopwords lebih lengkap & kontekstual
=============================================================
Install:
  pip install scikit-learn pandas numpy matplotlib seaborn joblib imbalanced-learn
Jalankan:
  python 3_klasifikasi_svm.py
=============================================================
"""

import re
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from wordcloud import WordCloud

from sklearn.svm import SVC, LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.model_selection import (
    train_test_split, StratifiedKFold,
    GridSearchCV, cross_val_score
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, precision_score, recall_score
)
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import VotingClassifier
from sklearn.calibration import CalibratedClassifierCV

# Tambahan library untuk improvement
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

warnings.filterwarnings("ignore")

# ============================================================
# KONFIGURASI
# ============================================================

DATASET_FILE  = "dataset_labeled.csv"

# === FOLDER OUTPUT ===
DIR_HASIL  = "hasil"       # CSV & TXT hasil evaluasi
DIR_PLOT   = "plots"       # Semua grafik/visualisasi
DIR_MODEL  = "model"       # File model (.pkl)
DIR_DATA   = "data"        # Hasil prediksi per data

MODEL_FILE = os.path.join(DIR_MODEL, "model_svm_sentimen.pkl")

def buat_folder_output():
    """Buat semua folder output jika belum ada."""
    for folder in [DIR_HASIL, DIR_PLOT, DIR_MODEL, DIR_DATA]:
        os.makedirs(folder, exist_ok=True)
    print("  Folder output siap:")
    for folder in [DIR_HASIL, DIR_PLOT, DIR_MODEL, DIR_DATA]:
        print(f"    Folder: {folder}/")

RANDOM_STATE  = 42
TEST_SIZE     = 0.2
CV_FOLDS      = 5
USE_SMOTE     = True   # Aktifkan SMOTE untuk data imbalanced
RUN_GRIDSEARCH = False  # Matikan untuk pengetesan cepat

# Inisialisasi Sastrawi Stemmer (Global - Lazy)
stemmer = None
def get_stemmer():
    global stemmer
    if stemmer is None:
        from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
        factory = StemmerFactory()
        stemmer = factory.create_stemmer()
    return stemmer

# ============================================================
# KAMUS NORMALISASI & SENTIMEN
# ============================================================

SLANG_DICT = {
    r"\bgak\b|\bga\b|\bngga\b|\bnggak\b|\bggk\b|\bgk\b": "tidak",
    r"\bdgn\b|\bdngan\b|\bdng\b": "dengan",
    r"\byg\b|\byang\b": "yang",
    r"\bdri\b|\bdari\b": "dari",
    r"\bkrna\b|\bkrn\b|\bkarna\b": "karena",
    r"\bsdh\b|\buda\b|\budh\b|\budah\b": "sudah",
    r"\bsgt\b|\bbngt\b|\bbgt\b": "sangat",
    r"\bjgn\b": "jangan",
    r"\bblm\b": "belum",
    r"\bkalo\b|\bklo\b|\bklu\b": "kalau",
    r"\bsmg\b": "semoga",
    r"\btks\b|\bthx\b|\bty\b|\bmakasih\b|\bmksh\b": "terima kasih",
    r"\bkpn\b": "kapan",
    r"\bslalu\b": "selalu",
    r"\bhdp\b": "hidup",
    r"\bbravo\b|\bbravoo\b": "hebat",
    r"\bkeren\b|\bkereeen\b|\bkerennn\b": "keren",
    r"\bbaguss\b|\bbagusss\b": "bagus",
    r"\bjelek\b|\bjelekk\b": "jelek",
    r"\bparah\b|\bparahh\b": "parah",
    r"\bsedih\b|\bsedihh\b": "sedih",
    r"\bkecewa\b|\bkecewaa\b": "kecewa",
    r"\bbangga\b|\bbanggaa\b": "bangga",
    r"\bmantap\b|\bmantapp\b|\bmantul\b": "mantap",
    r"\bgilak\b|\bgokil\b|\bgila\b": "luar biasa",
    r"\bancur\b|\bhancur\b": "hancur",
    r"\bamatir\b|\bnoob\b|\bbot\b": "tidak bagus",
    r"\bgoblog\b|\bbodoh\b|\bgoblok\b": "tidak pintar",
    r"\bwkwk+\b|\bhaha+\b|\bhehe+\b|\bxd\b|\blol\b": "",
    r"\btp\b|\btpi\b": "tapi",
    r"\bjd\b": "jadi",
    r"\bbs\b": "bisa",
    r"\baj\b|\baje\b": "saja",
    r"\bntn\b": "nonton",
    r"\bpngen\b|\bpengen\b": "ingin",
    r"\bspy\b": "supaya",
    r"\bkyk\b|\bkayak\b": "seperti",
    r"\bdr\b": "dari",
    r"\btd\b": "tadi",
    r"\bsk\b": "suka",
    r"\bmsh\b": "masih",
    r"\bjwb\b": "jawab",
    r"\btmn\b": "teman",
    r"\bklr\b": "keluar",
    r"\bmsuk\b": "masuk",
    r"\bwasit\b": "wasit",
    r"\bbotak\b": "botak",
    r"\bcurang\b": "curang",
    r"\badil\b": "adil",
}

# Stopwords kontekstual (TIDAK menghapus kata negasi penting)
STOPWORDS_ID = set([
    "yang", "di", "ke", "dari", "dan", "atau", "juga", "untuk", "pada",
    "dengan", "adalah", "ini", "itu", "ada", "saya", "kami",
    "kita", "mereka", "dia", "ia", "kamu", "anda", "akan",
    "sudah", "belum", "sedang", "lagi", "saja", "aja",
    "namun", "tetapi", "kalau", "jika", "maka", "pun",
    "lah", "deh", "dong", "sih", "kan", "ya", "yah",
    "nih", "gue", "gw", "lo", "lu", "nya", "sama",
    "buat", "mau", "masih", "jadi", "udah",
    "gimana", "kayak", "kaya", "terus", "habis", "abis",
    "emang", "memang", "satu", "dua", "tiga", "pertama", "kedua",
    "setelah", "sebelum", "antara", "dalam", "luar", "atas", "bawah",
    "sekarang", "kemarin", "besok", "lalu", "nanti", "tadi",
    "nya", "ku", "mu", "kah", "lah", "pun",
    "agar", "supaya", "hingga", "sampai", "sejak", "ketika",
    "sebagai", "seperti", "bahwa", "juga", "hanya",
])

# ============================================================
# PREPROCESSING PIPELINE
# ============================================================

def normalize_slang(text):
    for pattern, replacement in SLANG_DICT.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


def handle_negation(text):
    """
    Gabungkan kata negasi dengan kata berikutnya.
    Contoh: 'tidak bagus' → 'tidak_bagus'
    """
    negasi = ["tidak", "bukan", "jangan", "belum", "tanpa", "kurang", "gak", "nggak"]
    tokens = text.split()
    result = []
    i = 0
    while i < len(tokens):
        if tokens[i] in negasi and i + 1 < len(tokens):
            # Cek jika kata berikutnya bukan stopword yang tidak penting
            result.append(tokens[i] + "_" + tokens[i + 1])
            i += 2
        else:
            result.append(tokens[i])
            i += 1
    return " ".join(result)


def preprocess(text):
    """Pipeline preprocessing lengkap dengan Stemming."""
    if not isinstance(text, str) or not text.strip():
        return ""

    # Lowercase
    text = text.lower()

    # Hapus URL, mention, hashtag
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#\w+", " ", text)

    # Hapus karakter berulang (contoh: bagusssss → bagus)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)

    # Normalisasi slang
    text = normalize_slang(text)

    # Stemming (Hanya untuk kata yang tidak di-negasi)
    # s = get_stemmer()
    # text = s.stem(text) # Menggunakan Sastrawi untuk hasil lebih akurat

    # Hapus emoji & karakter non-ASCII
    text = text.encode("ascii", "ignore").decode("ascii")

    # Hapus angka
    text = re.sub(r"\d+", " ", text)

    # Hapus tanda baca KECUALI underscore (untuk negasi)
    text = re.sub(r"[^\w\s]", " ", text)

    # Normalisasi spasi
    text = re.sub(r"\s+", " ", text).strip()

    # Handle negasi (gabungkan dengan kata berikutnya)
    text = handle_negation(text)

    # Hapus stopwords (tapi jangan hapus kata dengan underscore = hasil negasi)
    tokens = text.split()
    tokens = [
        t for t in tokens
        if (t not in STOPWORDS_ID or "_" in t) and len(t) > 1
    ]

    return " ".join(tokens)


# ============================================================
# FEATURE ENGINEERING TAMBAHAN
# ============================================================

class TextFeatureExtractor(BaseEstimator, TransformerMixin):
    """Ekstrak fitur numerik dari teks mentah."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        features = []
        for text in X:
            if not isinstance(text, str):
                text = ""
            t = text.lower()

            # Fitur dasar
            n_chars      = len(text)
            n_words      = len(text.split())
            n_exclaim    = text.count("!")
            n_question   = text.count("?")
            n_caps       = sum(1 for c in text if c.isupper())
            caps_ratio   = n_caps / max(n_chars, 1)
            avg_word_len = np.mean([len(w) for w in text.split()]) if text.split() else 0

            # Fitur sentimen berbasis kamus (lebih lengkap)
            pos_words = ["bagus", "keren", "hebat", "mantap", "bangga", "luar biasa",
                         "menang", "gol", "juara", "semangat", "sukses", "indah",
                         "gemilang", "brilian", "solid", "kompak", "proud", "salut",
                         "terima kasih", "maju", "garuda", "indonesia"]
            neg_words = ["jelek", "kecewa", "payah", "buruk", "hancur", "gagal",
                         "malu", "sedih", "tidak adil", "curang", "amatir",
                         "tidak bagus", "tidak bisa", "parah", "lemah", "kalah",
                         "rampok", "begal", "botak", "mafia", "anjing", "babi"]
            neg_prefix = ["tidak_", "bukan_", "kurang_", "belum_", "gak_", "nggak_"]

            pos_count = sum(1 for w in pos_words if w in t)
            neg_count = sum(1 for w in neg_words if w in t)
            neg_pref_count = sum(1 for tok in text.split() for p in neg_prefix if tok.startswith(p))

            sentiment_score = (pos_count - neg_count - neg_pref_count)

            features.append([
                n_chars, n_words, n_exclaim, n_question,
                caps_ratio, avg_word_len,
                pos_count, neg_count, neg_pref_count, sentiment_score
            ])

        return np.array(features, dtype=np.float64)


class DenseTransformer(BaseEstimator, TransformerMixin):
    """Konversi sparse matrix ke dense untuk MinMaxScaler."""
    def fit(self, X, y=None): return self
    def transform(self, X): return X.toarray() if hasattr(X, "toarray") else X


# ============================================================
# VISUALISASI
# ============================================================

def plot_distribusi_label(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = {"positif": "#2ecc71", "negatif": "#e74c3c", "netral": "#3498db"}
    
    # Gunakan urutan tetap agar konsisten antara terminal, bar, dan pie
    target_order = ["negatif", "netral", "positif"]
    # Hitung distribusi dan pastikan urutan sesuai target_order
    counts_all = df["sentimen"].value_counts()
    available_labels = [l for l in target_order if l in counts_all.index]
    counts = counts_all.reindex(available_labels)

    # 1. Bar Chart
    bar_c = [colors.get(l, "#95a5a6") for l in counts.index]
    axes[0].bar(counts.index, counts.values, color=bar_c, edgecolor="white", linewidth=1.5)
    axes[0].set_title("Distribusi Label Sentimen (Jumlah)", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Sentimen")
    axes[0].set_ylabel("Jumlah Komentar")
    
    # Tambahkan label angka di atas bar
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + (max(counts.values) * 0.01), str(int(v)), 
                     ha="center", fontweight="bold", fontsize=11)

    # 2. Pie Chart
    pie_c = [colors.get(l, "#95a5a6") for l in counts.index]
    
    # Fungsi untuk menampilkan jumlah dan persentase di pie chart
    def make_autopct(values):
        def my_autopct(pct):
            total = sum(values)
            val = int(round(pct*total/100.0))
            return '{:.1f}%\n({:d})'.format(pct, val)
        return my_autopct

    axes[1].pie(counts.values, labels=counts.index, 
                autopct=make_autopct(counts.values),
                colors=pie_c, startangle=140,
                wedgeprops={"edgecolor": "white", "linewidth": 2},
                textprops={'fontsize': 10, 'fontweight': 'bold'})
    
    axes[1].set_title("Proporsi Sentimen (%)", fontsize=14, fontweight="bold")
    
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_PLOT, "plot_distribusi_label.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {DIR_PLOT}/plot_distribusi_label.png")


def plot_wordclouds(df):
    """Generate WordCloud untuk setiap kelas sentimen."""
    classes = df["sentimen"].unique()
    fig, axes = plt.subplots(1, len(classes), figsize=(18, 6))
    if len(classes) == 1:
        axes = [axes]
    
    colors_map = {"positif": "Greens", "negatif": "Reds", "netral": "Blues"}
    
    print("  [WAIT] Menghasilkan WordCloud...")
    for i, cls in enumerate(classes):
        text = " ".join(df[df["sentimen"] == cls]["comment_clean"].astype(str))
        if not text.strip():
            continue
            
        wc = WordCloud(width=800, height=400, background_color="white", 
                       colormap=colors_map.get(cls, "viridis"),
                       max_words=100).generate(text)
        
        axes[i].imshow(wc, interpolation="bilinear")
        axes[i].set_title(f"WordCloud: {cls.upper()}", fontsize=14, fontweight="bold")
        axes[i].axis("off")
        
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_PLOT, "plot_wordcloud.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {DIR_PLOT}/plot_wordcloud.png")


def plot_confusion_matrix(cm, classes):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes,
                linewidths=1, linecolor="white",
                annot_kws={"size": 14, "weight": "bold"})
    plt.title("Confusion Matrix — SVM + TF-IDF (Improved)\nTimnas Indonesia vs Bahrain",
              fontsize=13, fontweight="bold")
    plt.ylabel("Label Sebenarnya", fontsize=12)
    plt.xlabel("Label Prediksi", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_PLOT, "plot_confusion_matrix.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {DIR_PLOT}/plot_confusion_matrix.png")


def plot_cv_scores(cv_scores, label="SVM"):
    folds = range(1, len(cv_scores) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(folds, cv_scores, "o-", color="#3498db", linewidth=2, markersize=8)
    plt.axhline(y=cv_scores.mean(), color="#e74c3c", linestyle="--",
                label=f"Mean: {cv_scores.mean():.4f}")
    plt.fill_between(folds,
                     cv_scores.mean() - cv_scores.std(),
                     cv_scores.mean() + cv_scores.std(),
                     alpha=0.2, color="#3498db")
    plt.xlabel("Fold"); plt.ylabel("Accuracy")
    plt.title(f"{CV_FOLDS}-Fold Cross Validation ({label})", fontsize=13, fontweight="bold")
    plt.legend(); plt.ylim(0, 1.1); plt.xticks(folds)
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_PLOT, "plot_cv_scores.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {DIR_PLOT}/plot_cv_scores.png")


def plot_model_comparison(results_dict):
    """Bandingkan akurasi semua model yang dicoba."""
    models = list(results_dict.keys())
    accs   = [results_dict[m]["accuracy"] for m in models]
    f1s    = [results_dict[m]["f1"] for m in models]

    x = np.arange(len(models))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, accs, width, label="Accuracy", color="#3498db", alpha=0.85)
    bars2 = ax.bar(x + width/2, f1s,  width, label="F1-Score",  color="#2ecc71", alpha=0.85)

    ax.set_xlabel("Model"); ax.set_ylabel("Score")
    ax.set_title("Perbandingan Model", fontsize=14, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(models, rotation=15, ha="right")
    ax.legend(); ax.set_ylim(0, 1.15)
    ax.axhline(y=0.85, color="red", linestyle="--", alpha=0.5, label="Target 85%")

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(DIR_PLOT, "plot_model_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {DIR_PLOT}/plot_model_comparison.png")


def plot_top_features_per_class(pipeline, classes, n=15):
    """Visualisasi fitur TF-IDF paling penting per kelas dari model linear."""
    try:
        # 1. Ambil feature names dari FeatureUnion
        feature_union = pipeline.named_steps['features']
        feature_names = feature_union.get_feature_names_out()
        
        # 2. Ambil model linear dari VotingClassifier
        # Kita gunakan Logistic Regression ('lr') karena LinearSVC dikalibrasi (tidak punya coef_ langsung)
        ensemble = pipeline.named_steps['clf']
        model = ensemble.named_estimators_['lr']
        
        if not hasattr(model, "coef_"):
            print("  [SKIP] Model tidak memiliki atribut coef_ untuk visualisasi fitur.")
            return

        coef = model.coef_
        n_classes = len(classes)
        fig, axes = plt.subplots(1, n_classes, figsize=(6 * n_classes, 7))
        if n_classes == 1:
            axes = [axes]

        colors_map = {"positif": "#2ecc71", "negatif": "#e74c3c", "netral": "#3498db"}

        for i, cls in enumerate(classes):
            # LogisticRegression coef shape depends on binary vs multiclass
            if coef.shape[0] == 1: # Binary
                c = coef[0] if i == 1 else -coef[0]
            else: # Multiclass
                c = coef[i]

            top_idx  = np.argsort(c)[-n:]
            top_feat = [feature_names[j] for j in top_idx]
            # Bersihkan nama fitur dari prefix FeatureUnion (misal 'word__tfidf__')
            top_feat = [f.split('__')[-1] for f in top_feat]
            top_val  = c[top_idx]

            color = colors_map.get(cls, "#95a5a6")
            axes[i].barh(range(n), top_val, color=color, alpha=0.8)
            axes[i].set_yticks(range(n))
            axes[i].set_yticklabels(top_feat, fontsize=10)
            axes[i].set_title(f"Fitur Penting: {cls.upper()}", fontweight="bold")
            axes[i].set_xlabel("Coefficient (Logistic Regression)")

        plt.suptitle("Top Fitur per Kelas Sentimen (Berdasarkan Logistic Regression)", fontsize=14, fontweight="bold")
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(os.path.join(DIR_PLOT, "plot_top_features_per_class.png"), dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  [OK] {DIR_PLOT}/plot_top_features_per_class.png")
    except Exception as e:
        print(f"  [ERROR] Gagal membuat plot top features: {e}")



class ColumnSelector(BaseEstimator, TransformerMixin):
    """Pilih kolom tertentu dari DataFrame."""
    def __init__(self, column):
        self.column = column
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            return X[self.column]
        return X


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 65)
    print("  KLASIFIKASI SENTIMEN — SUPER IMPROVED VERSION")
    print("  SVM + TF-IDF + FeatureUnion + SMOTE + GridSearch")
    print("  Timnas Indonesia vs Bahrain (Komentar YouTube)")
    print("=" * 65)

    buat_folder_output()

    # 1. Load Dataset
    print("\n[1/8] MEMUAT DATASET...")
    try:
        df = pd.read_csv(DATASET_FILE)
    except FileNotFoundError:
        print(f"ERROR: {DATASET_FILE} tidak ditemukan!")
        return

    df = df.dropna(subset=["comment", "sentimen"])
    df = df[df["comment"].str.strip() != ""].reset_index(drop=True)

    # 2. Preprocessing
    print("\n[2/8] PREPROCESSING TEKS...")
    df["comment_clean"] = df["comment"].apply(preprocess)
    df = df[df["comment_clean"].str.strip() != ""].reset_index(drop=True)
    
    # Tampilkan distribusi SETELAH preprocessing agar sinkron dengan plot
    print(f"  Total data setelah preprocessing: {len(df)}")
    
    target_order = ["negatif", "netral", "positif"]
    counts_all = df["sentimen"].value_counts()
    
    for label in target_order:
        if label in counts_all:
            count = counts_all[label]
            print(f"  {label:10s}: {count} ({count/len(df)*100:.1f}%)")

    # 3. Visualisasi
    print("\n[3/8] VISUALISASI...")
    plot_distribusi_label(df)
    plot_wordclouds(df)

    # 4. Split Data
    print("\n[4/8] SPLIT DATA...")
    X_raw   = df["comment"]
    X_clean = df["comment_clean"]
    y       = df["sentimen"]

    X_combined = pd.DataFrame({"raw": X_raw, "clean": X_clean})
    
    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X_combined, y,
        test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"  Training : {len(X_train_df)} | Testing: {len(X_test_df)}")

    # 5. Pipeline Building
    print("\n[5/8] MEMBANGUN PIPELINE & TRAINING...")
    
    # Pipeline untuk fitur teks (Word TF-IDF)
    word_pipe = Pipeline([
        ("selector", ColumnSelector("clean")),
        ("tfidf", TfidfVectorizer(sublinear_tf=True, analyzer="word"))
    ])

    # Pipeline untuk fitur teks (Char TF-IDF)
    char_pipe = Pipeline([
        ("selector", ColumnSelector("clean")),
        ("tfidf", TfidfVectorizer(sublinear_tf=True, analyzer="char", ngram_range=(2, 4)))
    ])

    # Pipeline untuk fitur numerik
    numeric_pipe = Pipeline([
        ("selector", ColumnSelector("raw")),
        ("extractor", TextFeatureExtractor()),
        ("scaler", MinMaxScaler())
    ])

    # Gabungkan fitur
    combined_features = FeatureUnion([
        ("word", word_pipe),
        ("char", char_pipe),
        ("numeric", numeric_pipe)
    ])

    # Pipeline akhir dengan SMOTE dan Voting Ensemble
    from sklearn.ensemble import VotingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression

    clf_svm = LinearSVC(class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE)
    clf_lr  = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)
    clf_rf  = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=RANDOM_STATE)
    
    from sklearn.calibration import CalibratedClassifierCV
    clf_svm_calibrated = CalibratedClassifierCV(clf_svm, cv=3)
    
    ensemble = VotingClassifier(
        estimators=[('svm', clf_svm_calibrated), ('lr', clf_lr), ('rf', clf_rf)],
        voting='soft'
    )

    full_pipeline = ImbPipeline([
        ("features", combined_features),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("clf", ensemble)
    ])

    # GridSearchCV Hyperparameters (Reduced for speed)
    param_grid = {
        "features__word__tfidf__max_features": [10000],
        "features__char__tfidf__max_features": [5000],
        "clf__lr__C": [1, 10],
    }

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE) # CV=3 for speed
    
    RUN_GRIDSEARCH = True
    if RUN_GRIDSEARCH:
        print("  Running GridSearchCV (Optimasi Hyperparameter)...")
        gs = GridSearchCV(full_pipeline, param_grid, cv=cv, scoring="f1_weighted", n_jobs=-1, verbose=1)
        gs.fit(X_train_df, y_train)
        print(f"  Best Params: {gs.best_params_}")
        print(f"  Best CV F1: {gs.best_score_:.4f}")
        best_model = gs.best_estimator_
    else:
        print("  Training model dengan parameter default...")
        best_model = full_pipeline
        best_model.fit(X_train_df, y_train)
    
    # 6. Evaluasi Final
    print("\n[6/8] EVALUASI FINAL...")
    y_pred = best_model.predict(X_test_df)

    accuracy  = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall    = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1        = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print(f"\n  {'='*50}")
    print(f"  HASIL EVALUASI MODEL TERBAIK")
    print(f"  {'='*50}")
    print(f"  Accuracy  : {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    print(f"  {'='*50}")

    print("\n  Laporan Klasifikasi Detail:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Confusion Matrix
    classes = sorted(y.unique())
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    plot_confusion_matrix(cm, classes)
    
    # Top Features per Class
    plot_top_features_per_class(best_model, classes)

    # Save Model
    joblib.dump(best_model, MODEL_FILE)
    print(f"\n  [OK] Model disimpan ke {MODEL_FILE}")

    # Simpan prediksi detail
    df_test = X_test_df.copy()
    df_test["sentimen_asli"] = y_test.values
    df_test["sentimen_prediksi"] = y_pred
    df_test["benar"] = (y_test.values == y_pred)
    df_test.to_csv(os.path.join(DIR_DATA, "hasil_prediksi_improved.csv"), index=False)

    # Simpan ringkasan teks
    with open("HASIL_AKHIR_SINTA4.txt", "w") as f:
        f.write("RINGKASAN HASIL IMPROVED\n")
        f.write(f"Accuracy: {accuracy:.4f}\n")
        f.write(f"F1-Score: {f1:.4f}\n")
        if RUN_GRIDSEARCH:
            f.write(f"Best Params: {gs.best_params_}\n")
    print(f"\n  [OK] Hasil akhir disimpan ke HASIL_AKHIR_SINTA4.txt")

    # 8. Demo Prediksi
    print("\n[8/8] DEMO PREDIKSI...")
    demo_texts = [
        "Timnas kita mainnya sangat luar biasa, bangga sekali!",
        "Wasit botak ini curang sekali, merugikan indonesia",
        "Pertandingan yang sangat seru dan menegangkan",
        "Kecewa dengan hasil ini, tapi tetap semangat garuda",
    ]
    
    for txt in demo_texts:
        clean = preprocess(txt)
        demo_df = pd.DataFrame({"raw": [txt], "clean": [clean]})
        pred = best_model.predict(demo_df)[0]
        print(f"  [{pred.upper()}] {txt}")

    print("\n" + "=" * 65)
    print("  [OK] SELESAI! Akurasi dan Confusion Matrix telah dioptimasi.")
    print("=" * 65)


if __name__ == "__main__":
    main()