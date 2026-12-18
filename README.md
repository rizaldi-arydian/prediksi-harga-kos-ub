# Prediksi harga sewa kos di sekitar Universitas Brawijaya

Seberapa akurat harga sewa bulanan bisa diperkirakan dari lokasi, ukuran kamar, dan fasilitas? Pada 39 listing uji, **CatBoost menghasilkan rata-rata kesalahan absolut Rp155.035 per bulan**, turun 62,68% dibandingkan prediksi yang selalu memakai median harga data pengembangan.

## Hasil pada data uji

| Model | MAE per bulan | RMSE per bulan | MAPE | R² |
| --- | ---: | ---: | ---: | ---: |
| CatBoost | Rp155.035 | Rp200.388 | 13,23% | 0,840 |
| Median harga | Rp415.406 | Rp504.539 | 38,08% | -0,012 |

MAE menunjukkan rata-rata selisih absolut antara prediksi dan harga yang tercatat. Pada segmen Rp2 juta ke atas, model memperkirakan harga terlalu rendah untuk 3 dari 4 listing uji. Sampel ini masih terlalu kecil untuk menyimpulkan kinerja pada kos berharga tinggi.

## Cara memilih model

1. Kelompokkan 205 listing dalam radius 2 km dari Tugu Rektorat UB berdasarkan kesamaan alamat atau koordinat. Pembagian ini menjaga agar listing dari lokasi yang sama tidak muncul di kedua sisi evaluasi.
2. Sisihkan 39 listing dari 37 kelompok untuk pengujian akhir. Gunakan 166 listing lainnya untuk pengembangan.
3. Bandingkan regresi linear berganda, Random Forest, XGBoost, LightGBM, CatBoost, serta dua baseline menggunakan pembagian GroupKFold lima lipatan yang sama. Model menggunakan 20 fitur, termasuk jarak ke UB, luas kamar, dan fasilitas.
4. Pilih model berdasarkan rata-rata MAE validasi terendah. CatBoost memperoleh Rp192.716, disusul XGBoost dengan Rp198.427. Latih ulang model terpilih pada seluruh data pengembangan sebelum menguji hasilnya.

![MAE validasi lima lipatan untuk lima model dan dua baseline. Semakin kecil semakin baik.](validasi.png)

## Menjalankan analisis

Gunakan Python 3.12 dalam lingkungan virtual. Dataset asli tidak dibagikan karena memuat nama, alamat, dan koordinat kos. Perintah berikut memerlukan akses ke berkas asli dengan 205 baris dan struktur kolom yang diperiksa dalam [skrip Python](prediksi_harga_kos.py).

Simpan dataset di luar folder repositori. Contoh berikut menggunakan berkas satu tingkat di atas folder proyek.

```bash
python -m pip install -r requirements.txt
python prediksi_harga_kos.py --dataset ../dataset_kos.xlsx --cek-data-saja
python prediksi_harga_kos.py --dataset ../dataset_kos.xlsx --output ../hasil
```

Perintah kedua memeriksa data dan pemisahan kelompok tanpa melatih model. Perintah terakhir menghasilkan grafik, tabel validasi, dan metrik pengujian. Simpan log, manifest pembagian, dan prediksi per listing secara lokal karena dapat memuat identitas kos.

[Tabel validasi](perbandingan_model_5fold.csv) · [Tabel evaluasi uji](evaluasi_uji_vs_baseline.csv)

## Tim

Proyek kelompok mata kuliah Penerapan Kecerdasan Artifisial, FILKOM Universitas Brawijaya, 2026.

Kelompok 3 terdiri dari Rizaldi Arydian Febriyanto, Muhammad Ramadhika Esanof, Steven Lie, dan Muhammad Fawwaz Bazily. Repositori ini mendokumentasikan hasil kerja tim untuk portofolio Rizaldi Arydian Febriyanto.
