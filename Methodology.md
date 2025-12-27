# 1.	Dataset & Preprocessing Methodology
## 1.1.	NIH ChestX-ray14
Selection and the analysis of the dataset for this project, we selected the NIH ChestX-ray14 dataset, which is a standard for thoracic disease classification. We chose this dataset because it provides a sufficient amount of collection (112,120 chest X-ray images) which are labeled for 14 different conditions. During our analysis, we observed that the dataset has a multi-label structure. That means a patient could have multiple diseases at the same time. We also identified a significant class imbalance issue. While common diseases like Infiltration had over 20,000 examples. Rare diseases like Hernia had very few samples. To prevent the model from ignoring these rare classes, we decided to create a weighted learning strategy for our training process. [1] 

## 1.2.	Dataset Filtering (PA view only)
Before starting the training process, we decided to filter the dataset based on the position of X-Ray views. The original dataset contains both Anterior-Posterior (AP) and Posterior-Anterior (PA) views. We chose to limit our dataset to PA views only, as they usually offer better standardization for deep learning models. We implemented a script that scanned the metadata and selected only the rows where the position of data was labeled as "PA". Based on this filtered list, we recreated the file directory and updated the training/testing split to ensure that no AP images were included in our final dataset.

<p align="center">
  <img width="543" height="487" alt="image" src="https://github.com/user-attachments/assets/30bbcb7e-cf68-420f-94be-e70bac548362" />
Figure-1: Dataset Analysis and Filtering Workflow Diagram
</p>

## 1.3. Preprocessing Pipelines

Since unprocessed X-ray images generally contain noise and varying lighting conditions, we designed four different preprocessing scenarios to improve the model’s performance.

- **Intensity Enhancement:**  
  In the first scenario, we focused on improving contrast. We applied Gamma Correction and Contrast Limited Adaptive Histogram Equalization (CLAHE) to enhance lung details. An unsharp mask was also applied to emphasize edge information [3], [5].

- **Noise Reduction:**  
  In the second scenario, we aimed to reduce noise while preserving important structures. A median filter was used to smooth the image while maintaining edges. Additionally, CLAHE and a sharpening kernel were applied to highlight relevant anatomical features [3], [4].

- **Bone Suppression:**  
  We experimented with a bone suppression technique to prevent ribs from obscuring lung abnormalities. This was achieved by subtracting a blurred version of the image from the original, reducing bone brightness and enhancing soft tissue visibility [3].

- **Frequency Domain Filtering:**  
  Finally, we tested a preprocessing pipeline combining CLAHE with a Butterworth band-pass filter. This approach emphasizes specific structural details in the frequency domain while suppressing high-frequency noise [2], [3].

<p align="center">
<img width="689" height="310" alt="image" src="https://github.com/user-attachments/assets/1d5b9d5d-9c41-4775-82f9-a3364a7f0114" />
	Figure-2: Intensity Enhancement
</p>

<p align="center">
<img width="693" height="314" alt="image" src="https://github.com/user-attachments/assets/bcc9ddfc-b515-4429-8758-18bf7e156c4c" />
	Figure-3: Noise Reduction
</p>

<p align="center">
<img width="645" height="298" alt="image" src="https://github.com/user-attachments/assets/5fad0b38-bc72-4346-8400-eff6eae19097" />
	Figure-4: Bone Suppression
</p>

<p align="center">
<img width="640" height="283" alt="image" src="https://github.com/user-attachments/assets/0bdb5973-9803-486f-9591-d5d5c8ebd88a" />
	Figure-5: Frequency Domain Filtering
</p>


## 1.4.	Standardization for the Backend 

Independent of the chosen preprocessing strategy, we decided to put our processed dataset in a standard format. This method ensured the compatibility with our backend system. For every image in our dataset, we resized the resolution to 224x224 pixels. Even though the X-rays images in our dataset are originally in grayscale format we converted them into a 3-channel RGB format by repeating the grayscale channel three times. This decision was made to give us the opportunity to use pre-trained deep learning architectures (DenseNet, ResNet, etc.) that expect 3-channel input by default.

<p align="center">
<img width="749" height="329" alt="image" src="https://github.com/user-attachments/assets/398847f5-c2a5-415c-9372-8452c1631c64" />
	          Figure-6: Preprocessing Pipelines and Workflow Diagram
</p>

# 2.Model Architecture
## 2.1.DenseNet-121 Backbone
We have chosen DenseNet as the backbone of our model due to its proven success in medical image classification tasks. The dense connectivity technique used in DenseNet allows the outputs of previous layers to be utilized in all future layers within a dense block in the model, which mitigates the possible vanishing gradient issues we may encounter [6]. The pretrained ImageNet weights of DenseNet also allow for faster convergence and stable training. The segmented structure of DenseNet allows for the insertion of different modules between its dense blocks, which is perfect for our project. The dense blocks are made up of bottleneck layers with dense connectivity and make up a large part of the model. Bottleneck layers start with batch normalization and ReLU followed by a 1x1 convolutional layer, after which another batch normalization and ReLU, and end with one final 3x3 convolutional layer [6].

<p align="center">
<img width="947" height="209" alt="image" src="https://github.com/user-attachments/assets/ed8274ca-c73f-40ba-a69b-6545c6c99bf6" />
	          Figure-7: High Level Architecture of DenseNet-121
</p>

## 2.2.	Convolutional Block Attention Module (CBAM)
CBAM is an attention module comprised of two smaller components called channel attention module and spatial attention module respectively [7]. Neither component affects the input or output sizes of the layers before and after them thus allowing for easy insertion into our model. 

<p align="center">
<img width="488" height="406" alt="image" src="https://github.com/user-attachments/assets/76c352ff-7ece-463d-b116-2562cecc5b2d" />
	          Figure-8: High Level Architecture of CBAM
</p>

## 2.2.1.	Channel Attention Module
The channel attention module decides what features are important for a given task. The module applies average and max pooling to model the current features and passes them to an MLP. The sigmoid of the sum of the resulting features is multiplied with the current model features to update the feature map of the model [7].
## 2.2.2.	Spatial Attention Module
The spatial attention module focuses on where important regions are on the feature maps. Similarly to the channel attention module, it applies average and max pooling across channels to generate maps that highlight where important features are. These feature maps are concatenated to make a feature map with two channels which is passed through a convolutional layer without changing its size while reducing the channel count back down to one. The sigmoid of the resulting map is multiplied with the current feature map to highlight important spatial regions [7].  
## 2.2.3.	Overall Proposed Architecture
Our model adds a CBAM module after each dense block without changing the feature map size to avoid compatibility issues with subsequent dense blocks. By adding this module after each dense block, we aim to create a model that is more capable of detecting the small differences present in X-ray images without causing an excessive processing load on devices. Due to the precise nature of diagnosing thoracic diseases from X-ray images, we aim to optimize our model’s confidence and interpretability. We are planning on using F1 and F1 macro as our metrics during development to evaluate the performance of ou

