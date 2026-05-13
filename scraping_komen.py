"""
=============================================================
SCRIPT SCRAPING KOMENTAR YOUTUBE (TANPA API KEY) - BATCH MODE
Proyek: Klasifikasi Sentimen Komentar Timnas Indonesia vs Bahrain
=============================================================
Install: pip install youtube-comment-downloader pandas tqdm
Jalankan: python 1_scraping_youtube.py
=============================================================
"""

import time
import pandas as pd
from tqdm import tqdm
from youtube_comment_downloader import YoutubeCommentDownloader, SORT_BY_POPULAR, SORT_BY_RECENT

# ============================================================
# KONFIGURASI
# ============================================================

VIDEO_URLS = ["https://www.youtube.com/watch?v=h2Rs6u41nIg"]
    # Ganti dengan URL video Timnas Indonesia vs Bahrain
    # "https://www.youtube.com/watch?v=VIDEOID1",
    # "https://www.youtube.com/watch?v=VIDEOID2",


TARGET_COMMENTS  = 1000   # Total komentar yang ingin dikumpulkan per video
BATCH_SIZE       = 200    # Jumlah komentar per batch
JEDA_ANTAR_BATCH = 3      # Detik jeda antar batch (hindari rate limit)
JEDA_ANTAR_VIDEO = 5      # Detik jeda antar video
OUTPUT_FILE      = "dataset_komentar_raw.csv"

# ============================================================
# SCRAPING PER BATCH
# ============================================================

def scrape_batch(url, sort_by, batch_size, seen_ids):
    """Ambil satu batch komentar, skip yang sudah ada di seen_ids."""
    downloader = YoutubeCommentDownloader()
    batch = []

    try:
        generator = downloader.get_comments_from_url(url, sort_by=sort_by)
        for comment in generator:
            teks = comment.get("text", "").strip()
            cid  = comment.get("cid", "")

            if not teks or cid in seen_ids:
                continue

            batch.append({
                "video_url"   : url,
                "comment_id"  : cid,
                "username"    : comment.get("author", ""),
                "comment"     : teks,
                "likes"       : comment.get("votes", 0),
                "reply_count" : comment.get("replies", 0),
                "is_reply"    : comment.get("reply", False),
                "published_at": comment.get("time", ""),
            })

            if len(batch) >= batch_size:
                break

    except Exception as e:
        print(f"    ⚠ Error batch: {e}")

    return batch


def scrape_video(url, target, batch_size, jeda):
    """Scraping satu video dengan strategi batching."""
    all_comments = []
    seen_ids     = set()
    sort_modes   = [SORT_BY_POPULAR, SORT_BY_RECENT]
    sort_labels  = {SORT_BY_POPULAR: "Populer", SORT_BY_RECENT: "Terbaru"}
    batch_num    = 0

    print(f"  Target    : {target} komentar")
    print(f"  Batch size: {batch_size} | Jeda: {jeda}s")

    for sort_by in sort_modes:
        if len(all_comments) >= target:
            break

        label = sort_labels[sort_by]
        print(f"\n  Mode [{label}]")

        # Berapa batch yang dibutuhkan untuk mode ini
        sisa            = target - len(all_comments)
        batch_dibutuhkan = -(-sisa // batch_size)  # ceiling division

        for i in range(batch_dibutuhkan):
            if len(all_comments) >= target:
                break

            batch_num += 1
            sisa_sekarang = target - len(all_comments)
            ukuran_batch  = min(batch_size, sisa_sekarang)

            print(f"    Batch #{batch_num} ({label}) — target batch: {ukuran_batch} | terkumpul: {len(all_comments)}", end=" ... ")

            batch = scrape_batch(url, sort_by, ukuran_batch, seen_ids)

            if not batch:
                print("kosong, lanjut mode berikutnya")
                break

            # Tambahkan ke koleksi
            for c in batch:
                seen_ids.add(c["comment_id"])
            all_comments.extend(batch)

            print(f"✅ +{len(batch)} | Total: {len(all_comments)}")

            # Jeda sebelum batch berikutnya
            if len(all_comments) < target and i < batch_dibutuhkan - 1:
                time.sleep(jeda)

    return all_comments[:target]


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 60)
    print("  SCRAPING KOMENTAR YOUTUBE — BATCH MODE")
    print("=" * 60)

    if not VIDEO_URLS:
        print("\nERROR: VIDEO_URLS kosong!")
        print("Edit file ini, isi VIDEO_URLS dengan URL video YouTube.")
        print("\nContoh:")
        print('  VIDEO_URLS = [')
        print('      "https://www.youtube.com/watch?v=abc123",')
        print('  ]')
        print("\nMenjalankan mode DEMO...\n")
        demo_run()
        return

    semua_komentar = []

    for i, url in enumerate(VIDEO_URLS, 1):
        print(f"\n{'='*60}")
        print(f"[Video {i}/{len(VIDEO_URLS)}] {url}")
        print(f"{'='*60}")

        komentar = scrape_video(url, TARGET_COMMENTS, BATCH_SIZE, JEDA_ANTAR_BATCH)

        # Deduplikasi lintas video
        existing_ids = {c["comment_id"] for c in semua_komentar}
        unik = [c for c in komentar if c["comment_id"] not in existing_ids]
        semua_komentar.extend(unik)

        print(f"\n  Video selesai: {len(komentar)} komentar | Grand total: {len(semua_komentar)}")

        if i < len(VIDEO_URLS):
            print(f"  Jeda {JEDA_ANTAR_VIDEO}s sebelum video berikutnya...")
            time.sleep(JEDA_ANTAR_VIDEO)

    # Simpan
    print(f"\n{'='*60}")
    print(f"TOTAL KOMENTAR: {len(semua_komentar)}")

    if semua_komentar:
        df = pd.DataFrame(semua_komentar)
        df = df[df["comment"].str.strip() != ""].reset_index(drop=True)
        df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

        print(f"✅ Disimpan ke: {OUTPUT_FILE}")
        print(f"\nSTATISTIK:")
        print(f"  Total komentar  : {len(df)}")
        print(f"  Komentar utama  : {len(df[df['is_reply'] == False])}")
        print(f"  Balasan (reply) : {len(df[df['is_reply'] == True])}")
        print(f"\nPreview:")
        print(df[["username", "comment", "likes"]].head().to_string(index=False))

    print("\nScraping selesai!")
    print("Langkah selanjutnya: Jalankan script 2_labeling_sentimen.py")


def demo_run():
    """Buat dataset demo jika VIDEO_URLS kosong."""
    sample = [
        "Timnas Indonesia main bagus banget malam ini! Proud!",
        "Wasit tidak adil, banyak keputusan kontroversial",
        "Gol yang luar biasa dari striker kita!",
        "Permainan biasa saja, tidak ada yang istimewa",
        "Selamat Timnas! Kalian sudah berjuang keras",
        "Kecewa dengan hasil akhir pertandingan",
        "Garuda muda tampil memukau vs Bahrain",
        "Pertahanan kita masih lemah, perlu perbaikan",
        "Semangat terus Timnas Indonesia! Kami selalu dukung",
        "Pelatih harus evaluasi strategi permainan",
        "Suporter Indonesia terbaik di dunia!",
        "Sayang sekali gagal mencetak gol di babak kedua",
        "Penampilan pemain muda sangat menjanjikan",
        "Pertandingan seru dan menegangkan!",
        "Indonesia main keras tapi fair play",
        "Bahrain bermain sangat bagus juga harus diakui",
        "Bangga jadi orang Indonesia malam ini",
        "Semoga lolos ke babak selanjutnya",
        "Perlu banyak latihan lagi untuk kualitas lebih baik",
        "Luar biasa perjuangan anak bangsa!",
    ]
    demo_data = [{
        "video_url": "DEMO_VIDEO", "comment_id": f"c{i+1}",
        "username": f"user_{i+1}", "comment": c,
        "likes": i*3, "reply_count": i%4,
        "is_reply": False, "published_at": "1 hari yang lalu",
    } for i, c in enumerate(sample)]

    df = pd.DataFrame(demo_data)
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"Dataset demo dibuat: {OUTPUT_FILE} ({len(df)} komentar)")
    print("Isi VIDEO_URLS dengan URL nyata untuk data sesungguhnya.")


if __name__ == "__main__":
    main()