## Dataset Description & Preprocessing

### 1. Dataset Description

#### 1.1 NIH ChestX-ray14

The NIH ChestX-ray14 dataset contains 112,120 frontal chest X-ray images labelled for 14 different thoracic diseases, and it has become one of the most commonly used datasets in this research field. The dataset is comprised of posterior–anterior (images taken with the patient facing the detector) and anterior–posterior (images taken with the patient facing the machine) X-ray images, along with various details on each patient. All images in the dataset have a standard format of grayscale 1024×1024 images.

![Eight visual examples of common thorax diseases](https://github.com/user-attachments/assets/369830b1-c367-4f01-a8d7-7feee99048d0)

*Figure 1. Eight visual examples of common thorax diseases*

#### 1.2 Label Information

The dataset has a multi-label structure for 14 thoracic diseases, including Atelectasis, Consolidation, Infiltration, Pneumothorax, Edema, Emphysema, Fibrosis, Effusion, Pneumonia, Pleural Thickening, Cardiomegaly, Nodule, Mass, and Hernia. The labelling for the images has been done using NLP techniques applied to real radiologist reports. Due to the uncertain nature of NLP methods, the dataset contains some uncertain labels. However, the overall label accuracy of the dataset exceeds 90%. The dataset also suffers from class imbalance. While some classes have over 20,000 associated labels, others contain only around 2,000 samples. To address this issue, we plan to utilize weighted learning in our model.


![Chord diagram displaying the distributions of 14 disease categories with co-occurrence statistics](https://github.com/user-attachments/assets/9ba076e8-b921-4ad5-842a-006ed3534997)