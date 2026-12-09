# Deteksi Hama Cabai (YOLOv8n + ONNX Runtime)

Aplikasi Android berbasis **Kotlin & Jetpack Compose** untuk mendeteksi hama pada tanaman cabai secara *offline* menggunakan model **YOLOv8n** (`best.onnx`, `opset=12`) dan **ONNX Runtime**. Aplikasi ini dilengkapi visualisasi *bounding box* berwarna per kelas hama, pengatur *confidence threshold*, kartu gejala serta rekomendasi pengendalian, dan riwayat pemindaian.

## Fitur Utama

* **Deteksi Hama *Offline* (ONNX Runtime):** Menjalankan inferensi model YOLOv8n (`640x640`) beserta *Non-Maximum Suppression* (NMS) langsung di perangkat tanpa koneksi internet.
* **4 Kelas Hama Tanaman Cabai:**
    * **Kutu Daun** (*Myzus persicae* / *Aphis gossypii*)
    * **Kutu Kebul** (*Bemisia tabaci*)
    * **Thrips** (*Thrips parvispinus*)
    * **Ulat** (*Spodoptera litura* / *Helicoverpa armigera*)
* **Input Gambar Fleksibel:** Mendukung pengambilan foto langsung lewat **Kamera** maupun pemilihan gambar dari **Galeri**.
* **Visualisasi & Kontrol Deteksi:**
    * *Bounding box* multi-warna sesuai jenis hama beserta label dan persentase keyakinan.
    * *Slider* **Ambang Keyakinan (Confidence Threshold)** pada rentang **25% – 85%** (nilai *default* **40%**).
* **Kartu Rekomendasi Penanganan:** Menampilkan nama hama, nama ilmiah, jumlah titik terdeteksi, skor keyakinan tertinggi, gejala serangan, serta solusi pengendalian.
* **Riwayat Pemindaian:** Menyimpan daftar hasil pemindaian selama sesi aplikasi berjalan, memungkinkan pengguna meninjau ulang hasil atau menghapus riwayat.

## Teknologi & Stack

* **Bahasa & UI:** Kotlin, Jetpack Compose, Material Design 3
* **Machine Learning / Inference:** YOLOv8n (`best.onnx`), ONNX Runtime Android
* **IDE & Pengujian:** Android Studio, Emulator Android / Perangkat Fisik Android

## Struktur Proyek (Ringkas)

```text
├── app/
│   ├── src/
│   │   └── main/
│   │       ├── assets/
│   │       │   └── best.onnx          # Model YOLOv8n hasil export ONNX
│   │       └── java/com/example/deteksihamacabai/
│   │           └── MainActivity.kt    # UI Compose, inferensi ONNX, kartu solusi & riwayat
│   └── build.gradle.kts
└── README.mdgit --version