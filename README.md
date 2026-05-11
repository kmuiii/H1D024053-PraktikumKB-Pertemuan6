# Praktikum Kecerdasan Buatan - JARINGAN SYARAF TIRUAN (JST)

Repositori ini berisi implementasi algoritma Jaringan Saraf Tiruan (JST) yang dikerjakan pada Praktikum Kecerdasan Buatan. Terdapat dua metode utama yang diimplementasikan pada praktikum ini: **Perceptron** dan **Backpropagation**.

## Struktur Direktori

- `perception_or/`: source code implementasi algoritma **Perceptron** untuk menyelesaikan masalah gerbang logika OR.
- `backpropagation_xor/`: source code implementasi algoritma **Backpropagation** untuk menyelesaikan masalah gerbang logika XOR yang lebih kompleks.
- `HasilPerceptron.txt`: File log/output yang menyimpan hasil proses pelatihan (epoch) dan pengujian dari model Perceptron.
- `hasilBackpropagation.txt`: File log/output yang menyimpan hasil iterasi, pembaruan bobot, nilai error, dan output prediksi dari model Backpropagation.

## Penjelasan Singkat

### 1. Perceptron
Perceptron adalah bentuk jaringan saraf tiruan paling sederhana (Single-Layer). Pada praktikum ini, perceptron digunakan untuk memodelkan gerbang logika dasar (OR).

### 2. Backpropagation
Backpropagation adalah algoritma pembelajaran untuk jaringan saraf tiruan dengan lapisan tersembunyi (*Multi-Layer Perceptron*). Metode ini dirancang untuk menyelesaikan masalah yang tidak dapat dipisahkan secara linear (*non-linearly separable*), seperti gerbang logika XOR. Algoritma ini bekerja dengan meminimalkan *error* melalui proses perambatan balik (*backward pass*), yaitu dengan menyesuaikan bobot secara iteratif dari lapisan *output* kembali ke lapisan *input*.

## Cara Menjalankan Program

1. Clone Repositori

```bash
git clone https://github.com/kmuiii/H1D024053-PraktikumKB-Pertemuan6.git
```

2. Install Library yang Dibutuhkan

```bash
pip install numpy matplotlib
```

3. Menjalankan program Perceptron:

```bash
cd perception_or
python perceptron_or.py 
```

4. Menjalankan program Backpropagation:

```bash
cd backpropagation_xor
python backpropagtion_xor.py
```
