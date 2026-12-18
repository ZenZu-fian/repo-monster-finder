# R.E.P.O. Monster Finder — Visual Grounding untuk Monster Video Game R.E.P.O.

Tugas besar Visi Komputer (track **Visual Grounding**) · Andi Alfian Wahyudi (103012300190), S1 Informatika, Telkom University.

Proyek ini melokalisasi dan menamai 29 jenis monster di video game R.E.P.O. dari tangkapan layar, memakai model grounding open-vocabulary (Grounding DINO dan OWLv2). Isinya:

- **Pipeline data**: ekstraksi frame gameplay, pelabelan semi-otomatis (OWLv2 + deskripsi visual), dan test set sesi 2 yang dianotasi manual.
- **Eksperimen**: zero-shot dengan 4 bentuk query, fine-tuning Grounding DINO, dan uji statistik.
- **Aplikasi desktop**: menangkap layar game secara langsung, lalu menampilkan lokasi monster beserta 3 tebakan monster teratas, confidence, dan tips menghadapinya.

## Struktur

```
.
├── app/
│   ├── app.py              # aplikasi desktop (Tkinter)
│   ├── detector.py         # lokasi: Grounding DINO (prompt 29 monster); nama: DINOv2-small + regresi logistik atau Grounding DINO
│   ├── monsters.json       # nama, query deskripsi, label aksi, senjata, dan tips setiap monster
│   └── model/              # dinov2_head.npz (disertakan) + bobot Grounding DINO fine-tune (unduh terpisah)
├── notebooks/              # dijalankan di Google Colab, berurutan
│   ├── REPO_Train_YOLO.ipynb          # YOLO11 satu kelas, untuk melabeli Tick
│   ├── REPO_OWLv2_UjiQuery.ipynb      # uji awal bentuk query OWLv2
│   ├── REPO_Label_OWLv2.ipynb         # pelabelan semi-otomatis sesi 1 + sortir manual
│   ├── REPO_TestSet_Sesi2.ipynb       # test set sesi 2 (anotasi manual) + evaluasi OWLv2
│   ├── REPO_GroundingDINO.ipynb       # zero-shot, fine-tuning, mode aplikasi (eksperimen 1–2)
│   ├── REPO_Eksperimen3_DINO_DINOv2.ipynb    # eksperimen 3: lokasi G-DINO + nama DINOv2-small + regresi logistik
│   └── REPO_Analisis_Statistik.ipynb  # uji H1–H3 dan rentang kepercayaan 95%
├── requirements.txt        # dependensi aplikasi
├── requirements-notebooks.txt  # lingkungan notebook (Colab)
├── LICENSE                 # MIT (kode proyek)
└── THIRD_PARTY_NOTICES.md  # atribusi model, pustaka, dan data pihak ketiga
```

## Mereproduksi eksperimen (Google Colab)

Data gameplay tidak disertakan karena merupakan aset game komersial. Untuk mereproduksi:

1. Rekam gameplay R.E.P.O. dengan satu jenis monster per sesi, dua sesi per monster di peta berbeda. Simpan video sesi 1 di `My Drive/REPO_Vid/` dan video sesi 2 di `My Drive/REPO_Vid/Test Set/`. Nama file harus memuat nama monster, misalnya `Bowtie.mkv`.
2. Jalankan notebook berurutan di Colab (runtime GPU). Paket yang dipakai tercantum di `requirements-notebooks.txt`; paket yang belum ada di Colab dipasang otomatis oleh notebook:
   1. `REPO_Train_YOLO` (hanya untuk Tick)
   2. `REPO_Label_OWLv2`: label sesi 1 tersimpan ke `ProjectRM/Train/annotations.json`
   3. `REPO_TestSet_Sesi2`: anotasi manual di langkah 6, lalu langkah 7–9
   4. `REPO_GroundingDINO`: GPU L4/A100 disarankan, ±3,5–4 jam untuk 3 seed
   5. `REPO_Analisis_Statistik`: cukup CPU
   6. `REPO_Eksperimen3_DINO_DINOv2`: GPU T4 (atau CPU, lebih lama). Melatih classifier nama dari crop sesi 1 dan membandingkan eksperimen 1–3
3. Semua hasil tersimpan di `My Drive/ProjectRM/`. Bobot fine-tuning ada di `gdino_ft/seed<seed>/`, dan tabel hasil di `Eval/`.

## Menjalankan aplikasi

**Kebutuhan:** Windows 10/11 (overlay dan pemotretan jendela game khusus Windows; di Linux aplikasi memotret seluruh monitor), Python 3.10–3.12, internet saat pertama dijalankan. GPU NVIDIA sangat disarankan. Tanpa GPU, analisis berjalan di CPU dan satu pindaian bisa memakan ±7–18 detik.

**1. Siapkan lingkungan** (Command Prompt, di folder repositori ini):

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate

:: Hanya bila ada GPU NVIDIA (cek dengan: nvidia-smi). Pasang torch versi CUDA LEBIH DULU:
pip install torch --index-url https://download.pytorch.org/whl/cu126

pip install -r requirements.txt

:: Cek GPU terbaca (harus True bila memakai GPU):
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

**2. Salin model ke `app/model/`:**

- `dinov2_head.npz` (penebak nama, DINOv2 + regresi logistik) sudah disertakan.
- Bobot Grounding DINO fine-tune (`config.json` dan `model.safetensors`, ±700 MB) tidak disertakan karena ukurannya. Unduh dari: https://drive.google.com/drive/folders/1Ev2dr_otSsqYGTNGC7eacfQEHboRhwTY?usp=sharing, lalu letakkan di `app/model/`. Bobot ini juga dihasilkan notebook `REPO_GroundingDINO` di `ProjectRM/gdino_ft/seed44/`.
- Tanpa bobot fine-tune, aplikasi memakai Grounding DINO zero-shot (diunduh otomatis). Tanpa `dinov2_head.npz`, nama monster ditebak oleh Grounding DINO.

**3. Jalankan:**

```bat
cd app
python app.py
```

Saat pertama dijalankan, aplikasi mengunduh processor dan model dasar dari Hugging Face (butuh internet).

**Cara pakai:**
1. Jalankan R.E.P.O. dalam mode **windowed** atau **borderless** (bukan fullscreen eksklusif), lalu jalankan aplikasi ini dan tunggu sampai tombol *Pindai layar* aktif. Setelah itu klik ke dalam game; tidak perlu berpindah ke jendela aplikasi.
2. Tekan **F2** di dalam game (atau tombol **Pindai layar**) untuk menganalisis jendela game saat itu. Centang **Otomatis** untuk menganalisis setiap 1,5 detik.
3. Aplikasi menampilkan **satu kotak** di lokasi monster beserta **3 tebakan monster teratas**. Panel kanan berisi lokasi kotak, tabel 3 tebakan, dan **kartu monster**: nama, label aksi (merah = hindari, oranye = hati-hati, hijau = bisa dilawan), senjata efektif, dan tips. Klik tebakan #2 atau #3 di tabel untuk melihat kartunya. Kotak hanya digambar bila confidence kotak ≥ nilai *Confidence minimum*.
4. **Overlay di game** (Windows, aktif bawaan): hasil pindaian juga muncul langsung di atas layar game, berupa kotak merah di monster dan panel di sisi kanan (nama, label aksi, 3 tebakan, tips). Overlay tembus klik, jadi game tetap bisa dimainkan. Matikan lewat centang *Overlay di game* atau opsi `--no-overlay`.
5. **Buka gambar…** menganalisis screenshot yang tersimpan, tanpa harus menjalankan game.

**Opsi baris perintah:**

| Opsi | Bawaan | Keterangan |
|---|---|---|
| `--model` | `app/model` | folder bobot fine-tuning; bila tidak ada, dipakai zero-shot |
| `--window` | `R.E.P.O.` | judul jendela game yang dipotret; bila tidak ditemukan, seluruh monitor yang dipotret |
| `--monitor` | `1` | monitor yang dipotret bila jendela game tidak ditemukan (1 = monitor utama) |
| `--interval` | `1.5` | jeda mode otomatis (detik) |
| `--threshold` | `0.30` | confidence minimum awal |
| `--hotkey` | `<f2>` | hotkey global (format pynput, misalnya `<ctrl>+<f2>`) |
| `--classifier` | `app/model/dinov2_head.npz` | classifier nama (DINOv2 + regresi logistik) |
| `--no-overlay` | mati | jangan tampilkan hasil di atas layar game |
| `--namer` | `auto` | `auto` = DINOv2 bila file ada; `dinov2`; atau `gdino` (nama dari Grounding DINO) |

**Penanganan error:** pesan muncul bila model gagal dimuat, monitor tidak ada, layar gagal ditangkap, file gambar tidak valid, atau tidak ada kandidat dengan confidence cukup ("kemungkinan tidak ada monster"). Kalau hotkey global tidak bisa dipakai, tombol Pindai tetap berfungsi.

Aplikasi hanya memotret jendela game (atau seluruh monitor bila jendela game tidak ditemukan), seperti perekam layar. Aplikasi tidak membaca atau mengubah memori game.

## Lisensi dan atribusi

Kode proyek: MIT (`LICENSE`). Model, pustaka, sumber tips, dan R.E.P.O. memiliki lisensi atau hak cipta masing-masing; rinciannya ada di `THIRD_PARTY_NOTICES.md`. R.E.P.O. © semiwork. Frame gameplay dipakai hanya untuk keperluan akademik dan tidak didistribusikan ulang.
