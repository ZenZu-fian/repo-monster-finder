# Atribusi pihak ketiga

Kode di repositori ini berlisensi MIT (lihat `LICENSE`). Proyek ini memakai model, pustaka, dan data milik pihak lain berikut:

| Komponen | Dipakai untuk | Lisensi / sumber |
|---|---|---|
| Grounding DINO-Tiny (`IDEA-Research/grounding-dino-tiny`) | model utama (zero-shot dan fine-tuning), aplikasi | Apache-2.0 · S. Liu et al., ECCV 2024 |
| OWLv2 (`google/owlv2-base-patch16-ensemble`) | pelabelan semi-otomatis, pembanding | Apache-2.0 · M. Minderer et al., NeurIPS 2023 |
| Ultralytics YOLO11 | pelabelan monster Tick (notebook `REPO_Train_YOLO`) | AGPL-3.0 · https://github.com/ultralytics/ultralytics |
| Hugging Face Transformers | memuat, menjalankan, dan melatih model | Apache-2.0 |
| PyTorch | komputasi model | BSD-3-Clause |
| DINOv2-small (`facebook/dinov2-small`) | fitur untuk penebak nama monster (eksperimen 3, aplikasi) | Apache-2.0 · M. Oquab et al., TMLR 2024 |
| scikit-learn | regresi logistik penebak nama (notebook eksperimen 3) | BSD-3-Clause |
| mss | menangkap layar di aplikasi | MIT |
| pynput | hotkey global di aplikasi | LGPL-3.0 |
| Pillow, NumPy, pandas, SciPy, matplotlib | pengolahan data dan grafik | lisensi masing-masing (permisif) |
| Tips menghadapi monster (`app/monsters.json`) | kartu tips di aplikasi | diringkas dari Destructoid, "How to beat every monster in R.E.P.O."; Pony dari dq7reimagined.com dan Steam Community "The Full Guide - REPO"; tambahan Rugrat dan Trudge dari Dot Esports |
| R.E.P.O. | sumber gameplay yang direkam | © semiwork. Frame gameplay dipakai hanya untuk keperluan akademik dan **tidak** disertakan di repositori ini |

Bobot hasil fine-tuning merupakan turunan Grounding DINO-Tiny (Apache-2.0) dan tidak disertakan di repositori karena ukurannya (±700 MB).
