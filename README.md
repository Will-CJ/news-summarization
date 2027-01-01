# News Summarization

Ketik topik atau pertanyaan, lalu dapatkan satu rangkuman panjang berbahasa Inggris dari maksimal 10 berita, lengkap dengan sitasi. Semua model berjalan lokal.

## Cara menjalankan

Butuh [uv](https://docs.astral.sh/uv/) dan API key gratis dari [NewsAPI](https://newsapi.org/register).

```bash
cp .env.example .env
```

Isi `NEWSAPI_KEY` di `.env`, lalu:

```bash
uv run streamlit run app.py
```

Saat pertama dipakai, model diunduh dari Hugging Face (sekitar 5,5 GB). Kalau unduhan macet di 0 byte, jalankan dengan `HF_HUB_DISABLE_XET=1` di depan perintah.

## Alur

```
topik (diterjemahkan dulu kalau bahasa Indonesia)
 → NewsAPI: 30 kandidat → ambil teks lengkap dari halaman beritanya
 → buang yang tidak relevan dan duplikat → maksimal 10 artikel
 → BART: satu summary per artikel
 → kelompokkan summary per subtopik
 → PRIMERA: satu paragraf per kelompok
 → periksa tiap kalimat ke sumber, pasang sitasi → rangkuman akhir
```

| Model | Tugas |
|---|---|
| `facebook/bart-large-cnn` | Meringkas tiap artikel |
| `allenai/PRIMERA-multinews` | Menggabungkan beberapa summary menjadi satu paragraf |
| `sentence-transformers/all-MiniLM-L6-v2` | Mengukur kemiripan makna: relevansi, duplikat, kelompok, sitasi |
| `Helsinki-NLP/opus-mt-id-en` | Menerjemahkan topik bahasa Indonesia |

Kelompok yang hanya berisi satu artikel langsung memakai summary BART.

## Pemeriksaan fakta

PRIMERA kadang mengarang, jadi [cite.py](src/newsum/cite.py) membuang kalimat yang:

- tidak mirip dengan kalimat mana pun di sumber,
- memuat angka atau nama yang tidak ada di artikel yang disitasi,
- memuat kutipan yang tidak ada persis di sumber,
- mengulang kalimat sebelumnya atau terpotong.

Atribusi media karangan seperti "CNBC reports" dihapus, dan salah ketik nama diperbaiki.

**Yang belum tertangkap:** kalimat yang kata-katanya mirip sumber tetapi maknanya terbalik. Contoh nyata saat pengujian: sumber menulis harga minyak turun karena *harapan damai*, rangkumannya menulis karena *kekhawatiran perang*. Cek sumbernya sebelum memakai informasi penting.

## Pengaturan

Semua ada di [config.py](src/newsum/config.py). Yang paling berpengaruh:

- `CLUSTER_DISTANCE`: lebih besar berarti paragraf lebih sedikit dan lebih luas. Di 0,5 berita yang berbeda mulai tercampur.
- `MIN_RELEVANCE`: naikkan kalau berita yang melenceng masih masuk, turunkan kalau artikel yang didapat terlalu sedikit.
- `FUSION_INPUT`: `"summaries"` atau `"articles"`. Dengan `"articles"`, PRIMERA cenderung menyalin satu artikel.

## Waktu proses

Di Mac M5 (RAM 24 GB), 10 artikel butuh sekitar 35 detik untuk semua tahap model, ditambah beberapa detik untuk mengambil berita. Topik yang sama tidak diproses ulang selama cache masih ada (maksimal 1 jam).

## Test

```bash
uv run pytest
```

Uji dengan model asli (lebih lambat):

```bash
uv run pytest -m models
```

## Batasan NewsAPI gratis

100 request per hari (satu topik memakai 1 sampai 3), berita tertunda 24 jam, riwayat satu bulan, dan hanya boleh dipakai untuk development. Deploy publik butuh paket berbayar.
