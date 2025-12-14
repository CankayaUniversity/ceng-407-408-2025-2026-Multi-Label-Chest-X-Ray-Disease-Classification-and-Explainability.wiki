## Dataset Description & Preprocessing

### 1. Dataset Description

#### 1.1 NIH ChestX-ray14

The NIH ChestX-ray14 dataset contains 112,120 frontal chest X-ray images labelled for 14 different thoracic diseases, and it has become one of the most commonly used datasets in this research field. The dataset is comprised of posterior-anterior (images taken with the patient facing detector) and anterior–posterior (images taken with the patient facing machine) X-ray images along with various details on each patient. All images in the dataset have a standard format of grayscale 1024x1024 images [1].

![Eight visual examples of common thorax diseases](https://github.com/user-attachments/assets/369830b1-c367-4f01-a8d7-7feee99048d0)


#### 1.2 Label Information

The dataset has a multi-label structure for 14 thoracic diseases including Atelectasis, Consolidation, Infiltration, Pneumothorax, Edema, Emphysema, Fibrosis, Effusion, Pneumonia, Pleural Thickening, Cardiomegaly, Nodule, Mass and Hernia. The labelling for the images has been done with the use of NLP techniques on real radiologist reports. Due to the uncertain nature of NLPs, the dataset contains some uncertain labels. However, the overall label accuracy of the dataset is >90%. The dataset also contains an issue due to the class imbalance of images. Although some classes have over 20,000 labels associated with them, there are also those with only around 2000 labels. To get around this issue we are planning to utilize weighted learning in our model [1].


![Chord diagram displaying the distributions of 14 disease categories with co-occurrence statistics](https://github.com/user-attachments/assets/9ba076e8-b921-4ad5-842a-006ed3534997)

### 2. Frontal View–Based Filtering

First, we limit the dataset to chest X-ray images captured in the posterior–anterior (PA) view. We read the original metadata file and select only the rows where the **View Position** column is set to *PA*. Next, we scan the image directory tree and copy the corresponding PA images into a new folder named `FinalDataset_PA`.

After this step, we save a filtered metadata file, `metadata_pa_only.csv`, which contains information only for the selected PA images. Additionally, we generate a simple CSV file called `image_names_pa_only.csv` that stores only the names of the PA images.

We then rearrange the original training and testing splits for this PA-only subset. Using the filtered metadata, we create a set from the **Image Index** column. This set is used to filter the original `train_val_list.txt` and `test_list.txt` files. For each file, we retain only the entries whose image names appear in the PA set and write the results to `train_list_pa.txt` and `test_list_pa.txt`. As a result, all images listed in the training and testing files are PA-view images and are guaranteed to exist in the `FinalDataset_PA` directory.


### 3. Image Processing Scenarios

#### 3.1. Scenario 1:

<table>
  <tr>
    <td align="center">
      <img width="395" height="395"
           src="https://github.com/user-attachments/assets/c26474da-8c1b-4ece-b676-afd6861edf27" />
    </td>
    <td align="center">
      <img width="388" height="388"
           src="https://github.com/user-attachments/assets/4a66e557-08fa-40f3-bc7e-727d38c2d6a1" />
    </td>
  </tr>
</table>





We plan to apply an intensity enhancement pipeline to chest X-ray images in the dataset. First, we will normalize each image to the range of [0,1]. Then, we will keep that range as a single grayscale channel. Later, we will apply gamma correction (γ = 1.2), CLAHE with a low clip limit, and an unsharp mask for sharpening [3][5]. All of these steps are planned to improve contrast and make the images more understandable for our system. For each image, we plan to load it as a grayscale image with PIL and convert 16-bit images to 8-bit if necessary. We will then apply the enhancement pipeline and resize the result to 224×224 pixels using Albumentations (this will be needed for our deep learning model). After that, we will create a 3-channel RGB image by repeating the same grayscale channel three times, scale the values to [0, 255], convert to 8-bit, and save the result. This will give us images in a standard 224×224 RGB format as desired.




#### 3.2. Scenario 2:

<table>
  <tr>
    <td align="center">
      <img width="395" height="395"
           src="https://github.com/user-attachments/assets/238aa517-80c3-45ac-b42d-aff4b72f8bd1" />
    </td>
    <td align="center">
      <img width="388" height="388"
           src="https://github.com/user-attachments/assets/0ce39871-bdd2-4966-81bf-e82996ee5d5e" />
    </td>
  </tr>
</table>

We plan to use a second preprocessing pipeline based on OpenCV and NumPy. First of all, we will take each input image and convert them to 8-bit grayscale in the range of [0, 255]. Then, we will make sure the image has a single channel and apply a median filter [4]. This method will reduce noise in images while keeping their edges. After that, we will use CLAHE to increase local contrast and then apply a simple sharpening kernel to highlight important structures [3]. Finally, we will normalize the processed image back to the range of [0, 1] in float32 format. For each image, we plan to load it as a grayscale image with PIL and run this pipeline. We will resize the processed output to 224×224 pixels with Albumentations. After resizing, we will create a 3-channel RGB image by repeating the grayscale channel three times. Finally, we will scale the values to [0, 255], convert them to 8-bit, and save the result. This will give us images in a standard 224×224 RGB format that our deep learning model can use.

#### 3.3. Scenario 3:

<table>
  <tr>
    <td align="center">
      <img width="395" height="395"
           src="https://github.com/user-attachments/assets/945eb78a-6bda-49f4-8a26-276f74b1d3ea" />
    </td>
    <td align="center">
      <img width="388" height="388"
           src="https://github.com/user-attachments/assets/07c5c6f6-9af2-4b75-9360-96972975d26e" />
    </td>
  </tr>
</table>

We plan to use a second preprocessing pipeline based on OpenCV and NumPy. First of all, we will take each input image and convert them to 8-bit grayscale in the range of [0, 255]. Then, we will make sure the image has a single channel and apply a median filter [4]. This method will reduce noise in images while keeping their edges. After that, we will use CLAHE to increase local contrast and then apply a simple sharpening kernel to highlight important structures [3]. Finally, we will normalize the processed image back to the range of [0, 1] in float32 format. 

For each image, we plan to load it as a grayscale image with PIL and run this pipeline. We will resize the processed output to 224×224 pixels with Albumentations. After resizing, we will create a 3-channel RGB image by repeating the grayscale channel three times. Finally, we will scale the values to [0, 255], convert them to 8-bit, and save the result. This will give us images in a standard 224×224 RGB format that our deep learning model can use.

#### 3.4. Scenario 4:

<table>
  <tr>
    <td align="center">
      <img width="395" height="395"
           src="https://github.com/user-attachments/assets/b677c129-ba7e-47fe-aaff-ea56fab29b10" />
    </td>
    <td align="center">
      <img width="388" height="388"
           src="https://github.com/user-attachments/assets/58764e3d-7aba-46f2-9545-cdd67bcc0988" />
    </td>
  </tr>
</table>

In this method, we plan to combine CLAHE and a Butterworth band-pass filter for preprocessing. First of all, convert each image to 8-bit grayscale and apply CLAHE to improve local contrast [3]. Then we will move to the frequency domain with a 2D FFT and apply a Butterworth band-pass filter to emphasize structural details while reducing very low and very high frequencies. This idea follows previous work on frequency-domain enhancement of chest X-rays [2].

For each image, we will load it as a grayscale image with PIL, apply the CLAHE + Butterworth pipeline, and then resize the result to 224×224 pixels using Albumentations. After resizing, we will create a 3-channel RGB image by repeating the grayscale channel three times, scale the values to [0, 255], convert to 8-bit, and save the result. This will give us a 224×224 RGB format that our deep learning model can use.

### 4.References:
	[1] National Institutes of Health, “NIH Chest X-rays Dataset,” Kaggle, [Online]. 
Available: https://www.kaggle.com/datasets/nih-chest-xrays/data. 
Accessed: 9 Dec. 2025.

	[2] A. Giełczyk, A. Marciniak, M. Tarczewska & Z. Lutowski, “Pre-processing methods in chest X-ray image classification,” PLOS ONE, vol. 17, no. 4, e0265949, Apr. 2022. 
Available: https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0265949
Accessed: 9 Dec. 2025.

	[3] IEEE Xplore, “Article (document no. 10955260),” [Online]. 
Available: https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=10955260. 
Accessed: 9 Dec. 2025.

 	[4] “Median Filter – an overview,” ScienceDirect Topics, Elsevier, [Online]. 
Available: https://www.sciencedirect.com/topics/engineering/median-filter. 
Accessed: 9 Dec. 2025.

      [5] N. F. Sahib and Z. A. Hashim, “Contrast Image Enhancement by Gamma Correction,” Computer Engineering and Intelligent Systems, vol. 9, no. 7, 2018. 
Available: https://scispace.com/pdf/contrast-image-enhancement-by-gamma-correction-3upr34p2k1.pdf. 
Accessed: 9 Dec. 2025.

