# import library
import numpy as np
import matplotlib.pyplot as plt

# buat kelas perceptron
class Perceptron:
    # simpan learning  rate dan max epoch dalam constructor
    def __init__(self, alpha=0.01, epoch=10):
        self.alpha = alpha
        self.epoch = epoch

    # fungsi menghitung nilai y_in atau net
    def weighted_sum(self, x):
        return np.dot(x, self.w_[1:]) + self.w_[0]
    
    # fungsi menerapkan fungsi aktivasi bipolar
    def predict(self, x):
        return np.where(self.weighted_sum(x) >= 0.0, 1, -1)
    
    # fungsi membuar simulasi garis pemisah data
    def plot_decision_boundary(self, x, t, epoch):
        # membuat titik data input
        plt.scatter(x[:, 0], x[:, 1], c=t.ravel(), marker='o', edgecolor='k', cmap=plt.cm.RdYlBu)

        # menentukan limit tampilan bidang grafik
        x_min, x_max = x[:, 0].min() - 1, x[:, 0].max() + 1
        y_min, y_max = x[:, 1].min() - 1, x[:, 1].max() + 1

        # membuat garis pemisah
        x_vals = np.linspace(x_min, x_max, 100)
        y_vals = -(self.w_[0] + self.w_[1] * x_vals) / self.w_[2]
        plt.plot(x_vals, y_vals, 'b-', label=f'Decision boundary (Epoch {epoch+1})')

        plt.xlim(x_min, x_max)
        plt.ylim(y_min, y_max)
        plt.title(f"Decision Boundary Data Epoch {epoch+1}")
        plt.xlabel('x1')
        plt.ylabel('x2')
        plt.legend()
        plt.show()

    # fungsi utama perceptron
    def fit(self, x, t):
        # inisialisasi bobot dan bias awal = 0
        self.w_ = np.zeros(1 + x.shape[1])
        
        # menyimpan hasil pada HasilPerceptron.txt
        with open("HasilPerceptron.txt", "w") as f:
            f.write("Masalah OR dengan Perceptron\n")
            f.write("----------------------------\n")
            f.write(f"Input :\n{x}\n")
            f.write(f"Target:\n{t}\n")
            f.write(f"Bobot awal : {self.w_[1:]}\n")
            f.write(f"Bias awal : {self.w_[0]}\n")
            f.write(f"Learning rate : {self.alpha}\n")
            f.write(f"Max Epoch : {self.epoch}\n")

            # iterasi perceptron (epoch)
            for epoch in range(self.epoch):
                f.write(f"\nEpoch {epoch + 1}/{self.epoch}\n")
                f.write("----------\n")
                error = np.array([])

                # Iterasi setiap pasang matriks input dengan targetnya
                for xi, target in zip(x, t):
                    # Periksa input dengan model Perceptron
                    y_pred = self.predict(xi)

                    # Periksa apakah output sesuai target, jika iya maka error = 0
                    error = np.append(error, target - y_pred)

                    # Modifikasi bobot dengan Delta Rule, jika error = 0 makabobot tetap
                    update = self.alpha * error[-1]

                    # modifikasi bobot w
                    self.w_[1:] += update * xi

                    # modifikasi bias b
                    self.w_[0] += update

                    # menuliskan hasil tiap iterasi input pada satu epoch
                    f.write(f"Input: {xi}, Target: {target}, Prediksi: {y_pred}, Error: {error[-1]}, Bobot: {self.w_[1:]}, Bias: {self.w_[0]}\n")

                    # simulasikan garis pemisah model perceptron
                    self.plot_decision_boundary(x, t, epoch)

                    # menuliskan penjumlahan kuadrat error setiap input
                    f.write(f"Sum Square Error(SSE): {np.sum(error**2)}\n")

                    # Periksa kondisi berhenti, jika penjumlahan kuadrat error setiap input = 0 atau max epoch tercapai
                    if sum(error ** 2) == 0 or epoch + 1 == self.epoch:
                        f.write("--------------------------------------------------------------------------------\n")
                        f.write(f"Pelatihan berhenti pada epoch ke-{epoch + 1} karena ")
                        f.write("Sum Square Error(SSE) mencapai target.\n" if epoch + 1 != self.epoch else "max epoch tercapai.\n")

                        # menuliskan bobot terakhir
                        f.write(f"\nBobot akhir :{self.w_[1:]}\n")
                        f.write(f"Bias akhir :{self.w_[0]}")
                        break