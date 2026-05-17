# Submission 1: Developer Productivity with AI & Burnout

## Nama

Odi Elsamas

## Username Dicoding

odielsamas

---

# Dataset

Dataset yang digunakan pada proyek ini adalah **Developer Productivity with AI & Burnout** yang diperoleh dari Kaggle.

Link dataset:  
https://www.kaggle.com/datasets/mabubakrsiddiq/developer-productivity-with-ai-and-burnout

Dataset ini berisi simulasi data aktivitas developer yang mencerminkan produktivitas kerja, penggunaan tools AI, tingkat stres, serta risiko burnout dalam aktivitas software development.

## Informasi Dataset

- Jumlah data: 18.000 data
- Jumlah fitur input: 10 fitur
- Jumlah label target: 1 label
- Jenis permasalahan: Multi-class classification

## Fitur Dataset

### Fitur Numerikal

- AI*Tool_Usage*%
- Hours_Coded
- Code_Complexity_Score
- Bugs_Introduced
- Tasks_Completed
- Stress_Level_1_10
- Current_Burnout_Score
- Day

### Fitur Kategorikal

- Experience_Level

### Identifier

- User_ID

### Label Target

- Burnout_Risk
  - Low
  - Medium
  - High

---

# Masalah

Dalam industri teknologi modern, developer sering menghadapi tekanan kerja yang tinggi seperti deadline ketat, kompleksitas sistem yang meningkat, multitasking, dan tuntutan produktivitas yang tinggi.

Kondisi tersebut dapat menyebabkan stres berkepanjangan hingga burnout yang berdampak pada kesehatan mental, penurunan performa kerja, meningkatnya kesalahan coding, serta turunnya produktivitas tim.

Di sisi lain, penggunaan tools berbasis Artificial Intelligence (AI) mulai banyak digunakan untuk membantu developer meningkatkan efisiensi kerja. Namun, penggunaan AI belum tentu sepenuhnya mengurangi risiko burnout karena masih dipengaruhi oleh berbagai faktor lain seperti jam kerja, kompleksitas tugas, dan tingkat stres harian.

Berdasarkan permasalahan tersebut, proyek ini bertujuan untuk membangun model machine learning yang mampu memprediksi tingkat risiko burnout developer ke dalam tiga kategori yaitu Low, Medium, dan High.

---

# Solusi Machine Learning

Solusi machine learning yang dibangun pada proyek ini adalah model klasifikasi multi-class untuk memprediksi tingkat risiko burnout developer berdasarkan data aktivitas kerja, tingkat stres, produktivitas, dan penggunaan tools AI dalam proses development.

Model akan mempelajari pola hubungan antar fitur seperti:

- Tingkat pengalaman developer
- Jam kerja
- Kompleksitas kode
- Jumlah bug
- Produktivitas harian
- Tingkat stres
- Penggunaan AI tools

Target klasifikasi terdiri dari:

- Low
- Medium
- High

Model diharapkan mampu membantu perusahaan maupun tim engineering dalam melakukan deteksi dini terhadap potensi burnout sehingga dapat dilakukan tindakan preventif untuk menjaga kesehatan kerja dan produktivitas developer.

---

# Metode Pengolahan

Pada tahap preprocessing dan transformasi data dilakukan beberapa proses pengolahan data agar dataset siap digunakan untuk pelatihan model machine learning.

Tahapan yang dilakukan antara lain:

1. Membersihkan data dan memastikan tidak terdapat data kosong atau tidak valid.
2. Mengubah fitur kategorikal seperti Experience_Level menjadi representasi numerik menggunakan encoding.
3. Melakukan normalisasi pada fitur numerik agar distribusi data lebih stabil saat proses training.
4. Melakukan transformasi data menggunakan TensorFlow Transform (TFT).
5. Membagi dataset menjadi data training dan evaluation.

Seluruh proses preprocessing diintegrasikan ke dalam pipeline TensorFlow Extended (TFX) sehingga proses transformasi data menjadi konsisten dan reusable pada saat training maupun deployment.

---

# Arsitektur Model

Model machine learning yang digunakan adalah Artificial Neural Network (ANN) menggunakan TensorFlow dan Keras.

Arsitektur model terdiri dari:

- Input layer sesuai jumlah fitur hasil transformasi
- Dense layer dengan aktivasi ReLU
- Dropout layer untuk mengurangi risiko overfitting
- Dense hidden layer tambahan
- Output layer dengan aktivasi Softmax untuk klasifikasi multi-class

## Konfigurasi Model

### Optimizer

Adam

### Loss Function

Sparse Categorical Crossentropy

### Evaluation Metric

Sparse Categorical Accuracy

Arsitektur ini dipilih karena mampu mempelajari hubungan non-linear antar fitur yang memengaruhi risiko burnout developer.

---

# Metrik Evaluasi

Metrik evaluasi utama yang digunakan pada proyek ini adalah:

## Sparse Categorical Accuracy

Metrik ini digunakan untuk mengukur tingkat akurasi prediksi model terhadap label target multi-class.

Selain accuracy, evaluasi model juga dilakukan menggunakan TensorFlow Model Analysis (TFMA) pada pipeline TFX untuk memastikan model memenuhi threshold evaluasi sebelum deployment.

---

# Performa Model

Berdasarkan hasil evaluasi pipeline TFX, model berhasil melewati tahap Evaluator dan memperoleh status **BLESSED** yang ditandai dengan terbentuknya file `BLESSED` pada folder Evaluator/blessing.

Komponen Pusher juga berhasil dijalankan dan menghasilkan folder `serving_model` yang berisi model hasil training untuk kebutuhan serving atau deployment.

## Hasil Evaluasi Model

- Example Count: 18.000 data
- Sparse Categorical Accuracy: 0.96

Nilai accuracy tersebut menunjukkan bahwa model mampu melakukan klasifikasi tingkat risiko burnout developer dengan performa yang sangat baik pada data evaluasi.

Model mampu memprediksi kategori burnout risk yaitu:

- Low
- Medium
- High

berdasarkan pola hubungan antara tingkat stres, produktivitas kerja, penggunaan AI tools, kompleksitas kode, dan faktor-faktor lainnya yang terdapat pada dataset.

Pipeline machine learning berhasil diintegrasikan menggunakan:

- TensorFlow Extended (TFX)
- TensorFlow Transform (TFT)
- TensorFlow Model Analysis (TFMA)
- Evaluator
- Pusher

sehingga pipeline menjadi lebih modular, reproducible, scalable, dan siap digunakan pada production environment.
