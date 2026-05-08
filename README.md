**Digital Enhancement and Feature Extraction of Fingerprint Images 🔍**

This project focuses on improving the quality of fingerprint images and extracting their basic structural features using digital image processing techniques implemented in Python. It was developed within the scope of the Image Processing and Laboratory course at Istanbul Arel University.

**🚀 Project Overview**
The core objective is to convert noisy fingerprint images into clean, 1-pixel-wide "skeletons" that are ready for biometric matching algorithms. We achieve this through a multi-stage pipeline: 

***FFT Filtering:** Removing high-frequency noise in the frequency domain using a circular low-pass mask.  
***Otsu Segmentation:** Automatically finding the optimal threshold to create a clean binary (B&W) image.  
***Morphological Skeletonization:** Reducing ridges to their 1-pixel-wide centerlines.  
***Quantitative Evaluation:** Measuring the success of our filters using MSE, PSNR, and SSIM metrics.  

**🛠 Tech Stack & Tools**

**Language:** Python    

**Libraries:**


NumPy: For Fast Fourier Transform (FFT) operations.  


OpenCV (cv2): For image I/O, normalization, and Otsu thresholding.  


scikit-image: For skeletonization and structural similarity (SSIM) index.  


Matplotlib: For detailed visualization and histogram analysis.

**📐 Processing Pipeline**  

**1. Frequency Domain Processing (FFT)**  
We use the Fast Fourier Transform to shift the image from the spatial domain to the frequency domain. A circular mask with a radius ($r = 100$) is applied to keep smooth ridge components while eliminating random pixel noise.   
**2. Image Segmentation**  
Using Otsu’s Algorithm, we minimize within-class pixel variance to find the best global threshold. This is more robust against uneven lighting than simple global thresholding.  
**3. Skeletonization**  
Ridges are reduced to 1-pixel lines. This step is essential because it:  
*Removes ridge thickness while keeping the shape.  
*Enables the detection of minutiae (ridge endings and bifurcations).  
*Reduces data size for faster biometric processing.  

**📊 Performance Metrics**  
We evaluated 3 different fingerprint patterns (Whorl and Loop) with varying noise levels.  
| Image | MSE (Lower is Better) | PSNR (Higher is Better) | SSIM (Higher is Better) |
| :--- | :---: | :---: | :---: |
| **Parmak_Izi1.jpg** | 95.82 | 28.32 dB | 76.49% |
| **Parmak_Izi2.jpg** | 92.82 | 28.45 dB | 55.21% |
| **Parmak_Izi3.jpg** | 96.56 | 28.28 dB | 60.33% |
