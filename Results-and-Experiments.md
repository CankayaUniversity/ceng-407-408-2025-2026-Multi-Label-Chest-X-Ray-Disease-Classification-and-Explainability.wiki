*Results and Experiments*

**Model Structure Overview**
All models in this project share the same backbone and architecture, ensuring a consistent baseline for evaluation. 
- **Backbone Architecture:** DenseNet-121
- **Attention:** Convolutional Block Attention Module (CBAM)
- **Input Resolution:** 512×512 pixels (downscaled from 1024×1024)
- **Output Layer:** 14-class multi-label classification

**DenseNet-121 Backbone**
DenseNet-121 was chosen for its proven success in medical image classification.  Its dense connectivity passes outputs from each layer to all subsequent layers, reducing vanishing gradient issues. Pretrained ImageNet weights also allow faster and more stable training and the modular design of DenseNet makes it easy to add attention modules like CBAM.

**CBAM (Convolutional Block Attention Module)**
CBAM is an attention mechanism that refines feature maps along both channel and spatial dimensions.
-	**Channel Attention:** Determines which features are important by applying average and max pooling across the spatial dimensions, passing the results through a small MLP, and multiplying the resulting attention map with the original features.
-	**Spatial Attention:** Identifies important regions within the feature map by applying pooling across channels, concatenating the results, passing them through a convolution, and multiplying the resulting map with the original features.

By adding CBAM after each dense block, the models focus on important regions of the chest X-ray. This helps the model detect rare thoracic illnesses that might be missed by standard convolutional layers.


