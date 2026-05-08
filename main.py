import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize
from skimage.metrics import structural_similarity as ssim


def process_fingerprint(image_path):
    # 1. Görüntüyü Siyah-Beyaz olarak oku
    img = cv2.imread(image_path, 0)

    if img is None:
        print("Hata: Görüntü yüklenemedi! Dosya yolunu kontrol et.")
        return

    # 2. Fast Fourier Transform (FFT) - Frekans Alanı Dönüşümü
    dft = np.fft.fft2(img)
    dft_shift = np.fft.fftshift(dft)

    # 3. Frekans Alanında Filtreleme (Gürültü Azaltma)
    rows, cols = img.shape
    crow, ccol = rows // 2, cols // 2
    mask = np.zeros((rows, cols), np.uint8)
    r = 100  # Filtre yarıçapı
    cv2.circle(mask, (ccol, crow), r, 1, -1)
    fshift = dft_shift * mask

    # 4. Geri Dönüş (Inverse FFT)
    f_ishift = np.fft.ifftshift(fshift)
    img_back = np.fft.ifft2(f_ishift)
    img_back = np.abs(img_back)

    # 5. Image Segmentation (Thresholding)
    # Görüntüyü normalize et
    img_back_norm = cv2.normalize(img_back, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    # Otsu algoritması ile segmentasyon
    _, thresh = cv2.threshold(img_back_norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 6. Morfoloji (Skeletonization)
    skeleton = skeletonize(thresh > 0)

    # --- HİSTOGRAM HESAPLAMA ---
    hist_original = cv2.calcHist([img], [0], None, [256], [0, 256])
    hist_processed = cv2.calcHist([img_back_norm], [0], None, [256], [0, 256])

    # --- PERFORMANS METRİKLERİ ---
    # Boyutları eşitle (Eğer farklılık varsa)
    img_back_resized = cv2.resize(img_back_norm, (img.shape[1], img.shape[0]))

    # 1. MSE ve PSNR
    mse = np.mean((img - img_back_resized) ** 2)
    psnr = 20 * np.log10(255.0 / np.sqrt(mse)) if mse != 0 else 100

    # 2. SSIM (Yapısal Benzerlik Oranı)
    ssim_score, _ = ssim(img, img_back_resized, full=True, data_range=255)

    print(f"--- {image_path} Analizi ---")
    print(f"MSE: {mse:.2f}")
    print(f"PSNR: {psnr:.2f} dB")
    print(f"SSIM: %{ssim_score * 100:.2f}\n")

    # --- GÖRSELLEŞTİRME ---
    plt.figure(figsize=(18, 10))

    # Ana Görseller
    plt.subplot(241), plt.imshow(img, cmap='gray'), plt.title('1. Orijinal')
    plt.subplot(242), plt.imshow(20 * np.log(np.abs(dft_shift) + 1), cmap='gray'), plt.title('2. FFT Spektrumu')
    plt.subplot(243), plt.imshow(img_back_norm, cmap='gray'), plt.title('3. FFT Sonrası Temizleme')
    plt.subplot(244), plt.imshow(skeleton, cmap='gray'), plt.title('4. Sonuç (İskelet)')

    # Histogram Grafikleri
    plt.subplot(223)
    plt.plot(hist_original, color='blue')
    plt.title('Orijinal Resim Histogramı')
    plt.xlabel('Piksel Yoğunluğu (0-255)'), plt.ylabel('Piksel Sayısı')
    plt.fill_between(range(256), hist_original.flatten(), color='blue', alpha=0.1)

    plt.subplot(224)
    plt.plot(hist_processed, color='green')
    plt.title('Filtrelenmiş Resim Histogramı')
    plt.xlabel('Piksel Yoğunluğu (0-255)'), plt.ylabel('Piksel Sayısı')
    plt.fill_between(range(256), hist_processed.flatten(), color='green', alpha=0.1)

    # Başlık Metrikleri (Accuracy çıkarıldı, sadece MSE, PSNR ve SSIM var)
    plt.suptitle(f"Analiz: {image_path}\nMSE: {mse:.2f} | PSNR: {psnr:.2f} dB | SSIM: %{ssim_score * 100:.2f}",
                 fontsize=14, fontweight='bold')

    plt.tight_layout(rect=[0, 0.03, 1, 0.92])
    plt.show()


if __name__ == "__main__":
    process_fingerprint('Parmak_Izi1.jpg')

   # Parmak_Izi1.jpg
    #Parmak_Izi2.jpg
   # Parmak_Izi3.jpg