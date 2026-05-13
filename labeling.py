"""
=============================================================
SCRIPT LABELING SENTIMEN (Anotasi Manual + Auto-suggest)
Proyek: Klasifikasi Sentimen Komentar Timnas Indonesia vs Bahrain
=============================================================
Cara pakai:
1. Pastikan sudah ada file dataset_komentar_raw.csv dari script scraping
2. pip install pandas textblob
3. Jalankan: python 2_labeling_sentimen.py
=============================================================
Label Sentimen:
  positif  = komentar mendukung, pujian, semangat
  negatif  = komentar kritik, kecewa, marah
  netral   = komentar informasi, pertanyaan, netral
=============================================================
"""

import re
import pandas as pd

# ============================================================
# KAMUS KATA SENTIMEN BAHASA INDONESIA
# ============================================================

KATA_POSITIF = [
    # Ekspresi positif umum
    "bagus", "baik", "keren", "hebat", "luar biasa", "mantap", "oke", "top",
    "bagus banget", "keren banget", "hebat banget", "sangat bagus",
    # Dukungan & semangat
    "semangat", "bangga", "proud", "dukung", "support", "bisa", "maju",
    "garuda", "indonesia bisa", "maju terus", "ayo timnas", "ayo indonesia",
    "go indonesia", "go garuda",
    # Pujian permainan
    "gol", "menang", "kemenangan", "juara", "lolos", "sukses", "berhasil",
    "mencetak", "cantik", "indah", "spektakuler", "memukau", "gemilang",
    "brilian", "solid", "kompak", "dominan",
    # Ekspresi positif slang
    "sip", "joss", "uwow", "wkwk bagus", "hahaha keren", "gokil", "gilak",
    "mantul", "kece", "cakep", "jos gandos",
    # Emosi positif
    "senang", "bahagia", "gembira", "antusias", "excited", "terharu",
    "salut", "respect", "kagum", "takjub",
]

KATA_NEGATIF = [
    # Ekspresi negatif umum
    "buruk", "jelek", "payah", "lemah", "gagal", "kalah", "kekalahan",
    "memalukan", "malu", "parah", "hancur", "kacau", "berantakan",
    # Kritik permainan
    "tidak bagus", "kurang bagus", "kurang baik", "tidak bisa",
    "tidak konsisten", "tidak fokus", "tidak disiplin",
    "tackling kasar", "bermain kotor", "pelanggaran",
    # Kekecewaan
    "kecewa", "sedih", "sayang", "menyesal", "rugi", "sia-sia",
    "percuma", "zonk", "zonkk",
    # Kritik wasit/penyelenggara
    "wasit tidak adil", "wasit berat sebelah", "keputusan kontroversial",
    "curang", "tidak fair", "tidak sportif",
    # Ekspresi negatif slang
    "ancur", "amatir", "noob", "bot", "sampah", "buang waktu",
    # Emosi negatif
    "marah", "kesal", "benci", "muak", "mual", "stress",
    "frustrasi", "kelelahan", "pesimis",
    # Kritik pelatih/pemain
    "pelatih buruk", "taktik buruk", "strategi salah", "substitusi salah",
    "pemain tidak layak",
]

KATA_NETRAL = [
    # Pertanyaan
    "kapan", "dimana", "berapa", "siapa", "kenapa", "mengapa", "gimana",
    "bagaimana", "apakah",
    # Informasi
    "live", "streaming", "siaran", "jadwal", "nonton", "tayangan",
    "score", "skor", "hasil", "standing", "klasemen", "posisi",
    # Komentar observatif
    "pertandingan", "babak", "menit", "tambahan waktu", "perpanjangan",
    "penalti", "tendangan bebas", "corner", "offside",
]


# ============================================================
# FUNGSI AUTO-LABELING
# ============================================================

def preprocess_text(text):
    """Preprocessing teks sederhana."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)     # Hapus URL
    text = re.sub(r"@\w+", "", text)                # Hapus mention
    text = re.sub(r"#\w+", "", text)                # Hapus hashtag
    text = re.sub(r"[^\w\s]", " ", text)            # Hapus tanda baca
    text = re.sub(r"\s+", " ", text).strip()        # Normalisasi spasi
    return text


def auto_label(text):
    """Auto-labeling berdasarkan kamus kata sentimen."""
    text_clean = preprocess_text(text)
    
    pos_score = sum(1 for kata in KATA_POSITIF if kata in text_clean)
    neg_score = sum(1 for kata in KATA_NEGATIF if kata in text_clean)
    
    if pos_score > neg_score:
        return "positif"
    elif neg_score > pos_score:
        return "negatif"
    else:
        return "netral"


def auto_label_confidence(text):
    """Hitung confidence score untuk auto-labeling."""
    text_clean = preprocess_text(text)
    
    pos_score = sum(1 for kata in KATA_POSITIF if kata in text_clean)
    neg_score = sum(1 for kata in KATA_NEGATIF if kata in text_clean)
    total = pos_score + neg_score
    
    if total == 0:
        return "netral", 0.5  # Tidak ada kata kunci = netral dengan confidence rendah
    
    if pos_score > neg_score:
        return "positif", pos_score / total
    elif neg_score > pos_score:
        return "negatif", neg_score / total
    else:
        return "netral", 0.5


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():
    print("=" * 60)
    print("SCRIPT LABELING SENTIMEN")
    print("=" * 60)
    
    # Load dataset
    try:
        df = pd.read_csv("dataset_komentar_raw.csv")
        print(f"Dataset berhasil dimuat: {len(df)} komentar")
    except FileNotFoundError:
        print("ERROR: File dataset_komentar_raw.csv tidak ditemukan!")
        print("Jalankan dulu script 1_scraping_youtube.py")
        return
    
    # Filter hanya kolom yang diperlukan
    if "comment" not in df.columns:
        print("ERROR: Kolom 'comment' tidak ditemukan di dataset!")
        return
    
    # Hapus komentar kosong
    df = df.dropna(subset=["comment"])
    df = df[df["comment"].str.strip() != ""]
    df = df.reset_index(drop=True)
    print(f"Komentar valid (setelah hapus kosong): {len(df)}")
    
    # Auto-labeling
    print("\nMelakukan auto-labeling sentimen...")
    
    labels = []
    confidences = []
    
    for comment in df["comment"]:
        label, confidence = auto_label_confidence(comment)
        labels.append(label)
        confidences.append(round(confidence, 2))
    
    df["sentimen"] = labels
    df["confidence"] = confidences
    df["label_source"] = "auto"  # Tandai sebagai auto-label
    
    # Statistik distribusi label
    print("\nDISTRIBUSI LABEL AUTO-LABELING:")
    dist = df["sentimen"].value_counts()
    for label, count in dist.items():
        pct = count / len(df) * 100
        print(f"  {label:10s}: {count:4d} ({pct:.1f}%)")
    
    # Identifikasi komentar yang perlu review manual (confidence rendah)
    low_conf = df[df["confidence"] <= 0.5]
    print(f"\nKomentar perlu review manual (confidence ≤ 0.5): {len(low_conf)}")
    
    # Simpan dataset dengan label
    df.to_csv("dataset_labeled.csv", index=False, encoding="utf-8-sig")
    print(f"\nDataset berlabel disimpan ke: dataset_labeled.csv")
    
    # Simpan subset untuk review manual
    if len(low_conf) > 0:
        low_conf.to_csv("dataset_review_manual.csv", index=False, encoding="utf-8-sig")
        print(f"Komentar untuk review manual: dataset_review_manual.csv")
    
    # Preview dataset
    print("\nPREVIEW 10 KOMENTAR PERTAMA:")
    print("-" * 60)
    for _, row in df.head(10).iterrows():
        print(f"Komentar  : {row['comment'][:70]}...")
        print(f"Sentimen  : {row['sentimen']} (confidence: {row['confidence']})")
        print("-" * 60)
    
    print("\n✅ Labeling selesai!")
    print("⚠️  PENTING: Review manual dataset_review_manual.csv untuk akurasi lebih baik")
    print("Langkah selanjutnya: Jalankan script 3_klasifikasi_svm.py")


if __name__ == "__main__":
    main()