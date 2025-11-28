**LITERATURE REVIEW**

**Authors:**  
- Cevdet Alp Özgün – 202211406 
- Yaren Akdoğan – 202111046  
- Sezin Köroğlu – 202211046  
- İbrahim Taşpınar – 202111072   
- İpek Baş – 202211013  
- Salih Barkın Akkaya – 202211004  

---

## Abstract

In today’s medical field, chest X-ray images have an indispensable role in the diagnosis of thoracic diseases such as pneumonia, cardiomegaly and atelectasis. Quick and accurate diagnosis is crucial but the growing number of patients and the limited availability of radiologists can delay the results of X-rays. Deep learning techniques such as convolutional neural networks have shown great potential in the automation of disease detection thanks to their ability to detect multiple diseases and them allowing for models with accuracies comparable to human professionals. However, high accuracy is not the only relevant factor for real world clinical adoption. Doctors need to understand why a model makes a certain decision in order to trust and effectively use it. This is where explainable artificial intelligence methods such as Grad-CAM play an important role by visually highlighting the parts of an image that are relevant to the model’s prediction through heatmaps. Through this review, we aim to understand the challenges we may face in development and methods we can employ in overcoming them. We also attempt to understand methods used previously in studies to improve the interpretability and accuracy of models for clinical us 



## 1. Introduction

Chest X-ray images play an important role in diagnosing thoracic conditions, including pneumonia, cardiomegaly, and atelectasis [1,4]. The increasing volume of medical images, along with limited expert availability, has motivated the development of automated diagnosis systems based on deep learning [2]. Multi-label classification is particularly challenging in this context, as a single chest X-ray image may indicate multiple illnesses. Convolutional neural networks (CNNs) have become the dominant approach for image based medical diagnosis [2]. Transfer learning from large scale datasets such as ImageNet has further improved performance gains by providing pre-trained feature extractors. Alongside high classification accuracy, explainability has become one of the most important requirements for adoption in hospitals. Explainable AI (XAI) methods, such as Gradient-weighted Class Activation Mapping (Grad-CAM), allow doctors to view which parts of an image influence a model’s prediction [4]. This literature review focuses on deep learning models for multi-label chest X-ray classification, dataset characteristics, and explainability methods, in an attempt to understand what is required to improve on existing ideas and possible difficulties we may encounter during development.

## 2. Deep Learning and Convolutional Neural Networks

### 2.1 Fundamentals of Convolutional Neural Networks

Convolutional Neural Networks are a type of deep learning model particularly suited for image classification due to their ability to extract features via convolutional layers. Convolutional layers apply filters to the input image to learn patterns such as edges, textures, or shapes. As data goes through layers, the model learns how to recognize objects such as organs or lesions in medical images. Pooling layers are used to reduce the size of feature maps to decrease the computational cost and to allow the model to only focus on the most significant information. Activation functions are used to add non-linearity to models to allow models to learn more complex patterns. By applying these layers several times, models learn to differentiate and classify images effectively.

### 2.2 Transfer Learning in CNN Based Medical Imaging

Due to the limited availability of medical image datasets, transfer learning is widely adopted in an effort to make the most of the lacking data. CNNs that have been pre-trained on large datasets to detect general objects are fine-tuned on chest X-ray images [2,7]. This method allows models to benefit from the detection capabilities of the pre-trained models, while still being customizable enough for optimization for medical images. This approach also decreases the required training time for models as less work needs to be done during feature extraction compared to a standard CNN model. Although there are many different pre-trained model alternatives with different capabilities, ResNet, AlexNet and DenseNet appear to be the most popular [1,2,4,5,6,7].

### 2.3 CNN Architectures Used in Chest X-Ray Analysis

#### 2.3.1 AlexNet

AlexNet has been applied in chest X-ray classification for pneumonia and other thoracic diseases. For example, [7] used AlexNet for pneumonia detection, reporting around 81% accuracy. In another study, [5] combined AlexNet features with image processing methods to classify multiple thoracic conditions.

#### 2.3.2 ResNet & DenseNet

#### 2.3.3 Transformer (SwinCheX)

---

## 3. Datasets and Multi-Label Classification

### 3.1 NIH ChestX-ray14

### 3.2 CheXpert

### 3.3 Multi-Label Classification Challenges

---

## 4. Explainable AI (XAI) Approaches

### 4.1 Importance of Explainability

### 4.2 Grad-CAM

---

## 5. Findings from Related Works

### 5.1 DenseNet121, CheXNet, and Other Chest X-Ray Models

### 5.2 Uncertainty and Class Imbalance

### 5.3 Explainability and Grad-CAM

### 5.4 Limitations of Current Models and Multimodal Models

### 5.5 Summary

---

## 6. Conclusion

---

## 7. References