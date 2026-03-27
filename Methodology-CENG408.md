# 1.	Dataset & Preprocessing Methodology
## 1.1.	NIH ChestX-ray14
Selection and the analysis of the dataset for this project, we selected the NIH ChestX-ray14 dataset, which is a standard for thoracic disease classification. We chose this dataset because it provides a sufficient amount of collection (112,120 chest X-ray images) which are labeled for 14 different conditions. During our analysis, we observed that the dataset has a multi-label structure. That means a patient could have multiple diseases at the same time. We also identified a significant class imbalance issue. While common diseases like Infiltration had over 20,000 examples. Rare diseases like Hernia had very few samples. To prevent the model from ignoring these rare classes, we decided to create a weighted learning strategy for our training process. [1] 

## 1.2.	Dataset Filtering (PA view only)
Before starting the training process, we decided to filter the dataset based on the position of X-Ray views. The original dataset contains both Anterior-Posterior (AP) and Posterior-Anterior (PA) views. We chose to limit our dataset to PA views only, as they usually offer better standardization for deep learning models. We implemented a script that scanned the metadata and selected only the rows where the position of data was labeled as "PA". Based on this filtered list, we recreated the file directory and updated the training/testing split to ensure that no AP images were included in our final dataset.

<p align="center">
  <img width="543" height="487" alt="image" src="https://github.com/user-attachments/assets/30bbcb7e-cf68-420f-94be-e70bac548362" />
</p>

<p align="center">
Figure-1: Dataset Analysis and Filtering Workflow Diagram
</p>

## 1.3.	Preprocessing Pipelines
	Since unprocessed X-ray images generally contain noise or varying lighting conditions, we designed four different preprocessing scenarios to improve the model's performance.
### 1.3.1.	Preprocessing Methods That Have Been Implemented

These are the processing methods we have already implemented to see their effects on the results of our model training and to see whether or not they are suitable for the full application.

-	**Intensity Enhancement:** In the first scenario, we focused on improving contrast. We applied Gamma Correction and Contrast Limited Adaptive Histogram Equalization (CLAHE) to make the details of lungs more visible. We also added an unsharp mask to make clear the edges [3],[5]. This method ultimately proved slightly less effective than simply using the images as they were found in the dataset and was discarded.

### 1.3.2.	Preprocessing Methods That Will Be Implemented

These are the processing methods we are planning to implement after reaching a sufficient stage of development, where we can focus on minor improvements. We have applied these methods on a smaller scale to a limited number of images; however, we have not retrained the model or processed the full dataset using them.

-	**Noise Reduction:** In the second scenario, we decided to reduce noise. We used a median filter to make the image smoother while preserving edges. Also, by CLAHE and a sharpening kernel, we highlighted the desired structures [3],[4].

-	**Bone Suppression:** We experimented with a bone suppression technique to prevent the ribs from hiding lung abnormalities. We achieved this by subtracting a blurred version of the image from the original. That caused reducing the brightness of the bone structures and made the soft tissue clearer [3].

-	**Frequency Domain Filtering:** Finally, we tested a method combining CLAHE with a Butterworth band-pass filter. This allowed us to emphasize specific structural details in the frequency domain while removing high-frequency noise [2],[3].



<p align="center">
<img width="689" height="310" alt="image" src="https://github.com/user-attachments/assets/1d5b9d5d-9c41-4775-82f9-a3364a7f0114" />
</p>
<p align="center">
	Figure-2: Intensity Enhancement
</p>


<p align="center">
<img width="693" height="314" alt="image" src="https://github.com/user-attachments/assets/bcc9ddfc-b515-4429-8758-18bf7e156c4c" />
</p>
<p align="center">
	Figure-3: Noise Reduction
</p>

<p align="center">
<img width="645" height="298" alt="image" src="https://github.com/user-attachments/assets/5fad0b38-bc72-4346-8400-eff6eae19097" />
</p>

<p align="center">
	Figure-4: Bone Suppression
</p>


<p align="center">
<img width="640" height="283" alt="image" src="https://github.com/user-attachments/assets/0bdb5973-9803-486f-9591-d5d5c8ebd88a" />
</p>

<p align="center">
	Figure-5: Frequency Domain Filtering
</p>


## 1.4.	Standardization for the Backend 

Independent of the chosen preprocessing strategy, we decided to put our processed dataset in a standard format. This method ensured the compatibility with our backend system. For every image in our dataset, we resized the resolution to 224x224 pixels. Even though the X-rays images in our dataset are originally in grayscale format we converted them into a 3-channel RGB format by repeating the grayscale channel three times. This decision was made to give us the opportunity to use pre-trained deep learning architectures (DenseNet, ResNet, etc.) that expect 3-channel input by default.

<p align="center">
<img width="749" height="329" alt="image" src="https://github.com/user-attachments/assets/398847f5-c2a5-415c-9372-8452c1631c64" />
</p>

<p align="center">
	          Figure-6: Preprocessing Pipelines and Workflow Diagram
</p>


