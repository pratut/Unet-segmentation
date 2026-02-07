---
title: UNet Image Segmentation - Mathematical Documentation
author: Prastut Bhattarai
date: 25/12/2025
---

## Overview

This project implements a U-Net model for semantic segmentation on the PASCAL VOC 2012 dataset. The model uses a ResNet34 backbone with ImageNet pre-trained weights to segment images into 21 different classes. This document provides a mathematical perspective on the architecture and methodology.

## Mathematical Foundation

### UNet Architecture

The U-Net architecture consists of an encoder-decoder structure with skip connections that preserve spatial information:

- **Encoder**: Feature extraction through downsampling
- **Decoder**: Semantic information reconstruction through upsampling
- **Skip Connections**: Information flow between corresponding encoder and decoder layers

Mathematically, the U-Net can be represented as:
```
Y = D(E(X)) + Σᵢ S(Eᵢ(X), Dᵢ(Z))
```
Where:
- `X` is the input image
- `E` is the encoder function
- `D` is the decoder function
- `S` represents skip connections
- `Z` represents intermediate representations

### Convolution Operations

For each convolutional layer in the network:
```
y[m,n] = (x * w)[m,n] + b = Σᵢ Σⱼ x[m-i,n-j] · w[i,j] + b
```

Where:
- `x` is the input feature map
- `w` is the convolution kernel
- `b` is the bias term
- `*` denotes 2D convolution operation

### Skip Connection Formula

The skip connections concatenate or add features from encoder to decoder:
```
F_dec_l = σ(W_l * (F_enc_l ⊕ F_dec_(l+1)) + b_l)
```

Where:
- `F_enc_l` is the encoder feature at level `l`
- `F_dec_l` is the decoder feature at level `l`
- `⊕` represents concatenation or addition operation
- `σ` is the activation function
- `W_l` and `b_l` are learnable parameters

## Dataset Visualization
LINK: https://www.kaggle.com/datasets/gopalbhattrai/pascal-voc-2012-dataset/data
- Datasize: [3.52GB] (VOC2012)
- Total Images: 2920 (VOC2012_train_val)
- Train batches: 183
- Val batches: 182
- Images batch shape: torch.Size([8, 3, 224, 224])
- Masks batch shape: torch.Size([8, 224, 224])

<img src = './imgs/image.png'>
<img src = './imgs/sample_with_pixel_label.png'>

## UNet Architecture Theory

<img src = './imgs/u_net.webp'>

## Model used in code
(backbone: resent34, encoder_weight: imagenet, num_class: 21)

```
===============================================================================================
Layer (type:depth-idx)                        Output Shape              Param #
===============================================================================================
Unet                                          [32, 21, 224, 224]        --
├─ResNetEncoder: 1-1                          [32, 3, 224, 224]         --
│    └─Conv2d: 2-1                            [32, 64, 112, 112]        (9,408)
│    └─BatchNorm2d: 2-2                       [32, 64, 112, 112]        (128)
│    └─ReLU: 2-3                              [32, 64, 112, 112]        --
│    └─MaxPool2d: 2-4                         [32, 64, 56, 56]          --
│    └─Sequential: 2-5                        [32, 64, 56, 56]          --
│    │    └─BasicBlock: 3-1                   [32, 64, 56, 56]          (73,984)
│    │    └─BasicBlock: 3-2                   [32, 64, 56, 56]          (73,984)
│    │    └─BasicBlock: 3-3                   [32, 64, 56, 56]          (73,984)
│    └─Sequential: 2-6                        [32, 128, 28, 28]         --
│    │    └─BasicBlock: 3-4                   [32, 128, 28, 28]         (230,144)
│    │    └─BasicBlock: 3-5                   [32, 128, 28, 28]         (295,424)
│    │    └─BasicBlock: 3-6                   [32, 128, 28, 28]         (295,424)
│    │    └─BasicBlock: 3-7                   [32, 128, 28, 28]         (295,424)
│    └─Sequential: 2-7                        [32, 256, 14, 14]         --
│    │    └─BasicBlock: 3-8                   [32, 256, 14, 14]         (919,040)
│    │    └─BasicBlock: 3-9                   [32, 256, 14, 14]         (1,180,672)
│    │    └─BasicBlock: 3-10                  [32, 256, 14, 14]         (1,180,672)
│    │    └─BasicBlock: 3-11                  [32, 256, 14, 14]         (1,180,672)
│    │    └─BasicBlock: 3-12                  [32, 256, 14, 14]         (1,180,672)
│    │    └─BasicBlock: 3-13                  [32, 256, 14, 14]         (1,180,672)
│    └─Sequential: 2-8                        [32, 512, 7, 7]           --
│    │    └─BasicBlock: 3-14                  [32, 512, 7, 7]           (3,673,088)
│    │    └─BasicBlock: 3-15                  [32, 512, 7, 7]           (4,720,640)
│    │    └─BasicBlock: 3-16                  [32, 512, 7, 7]           (4,720,640)
├─UnetDecoder: 1-2                            [32, 16, 224, 224]        --
│    └─Identity: 2-9                          [32, 512, 7, 7]           --
│    └─ModuleList: 2-10                       --                        --
│    │    └─UnetDecoderBlock: 3-17            [32, 256, 14, 14]         2,360,320
│    │    └─UnetDecoderBlock: 3-18            [32, 128, 28, 28]         590,336
│    │    └─UnetDecoderBlock: 3-19            [32, 64, 56, 56]          147,712
│    │    └─UnetDecoderBlock: 3-20            [32, 32, 112, 112]        46,208
│    │    └─UnetDecoderBlock: 3-21            [32, 16, 224, 224]        6,976
├─SegmentationHead: 1-3                       [32, 21, 224, 224]        --
│    └─Conv2d: 2-11                           [32, 21, 224, 224]        3,045
│    └─Identity: 2-12                         [32, 21, 224, 224]        --
│    └─Activation: 2-13                       [32, 21, 224, 224]        --
│    │    └─Identity: 3-22                    [32, 21, 224, 224]        --
===============================================================================================
Total params: 24,439,269
Trainable params: 3,154,597
Non-trainable params: 21,284,672
Total mult-adds (Units.GIGABYTES): 196.10
===============================================================================================
Input size (MB): 19.27
Forward/backward pass size (MB): 3776.45
Params size (MB): 97.76
Estimated Total Size (MB): 3893.47
===============================================================================================
```

## Mathematical Loss Functions

### Combined Dice + Cross-Entropy Loss (Multiclass)

$$\mathcal{L} = \mathcal{L}_{\text{Dice}}(\mathbf{z}, \mathbf{y}) + \mathcal{L}_{\text{CE}}(\mathbf{z}, \mathbf{y}) $$

- **Inputs**: logits $\mathbf{z} \in \mathbb{R}^{B \times C \times H \times W}$, labels $\mathbf{y} \in \{0,\dots,C-1\}^{B \times H \times W}$

**Cross-Entropy** (pixel-wise):
$$\mathcal{L}_{\text{CE}}=-\frac{1}{N}\sum_i \log p_{i,y_i}, \quad p_{i,c} = \frac{e^{z_{i,c}}}{\sum_k e^{z_{i,k}}}$$

**Dice Loss** (region-wise):
$$\mathcal{L}_{\text{Dice}}=1 - \frac{1}{C} \sum_{c=1}^{C}\frac{2\sum_i p_{i,c} g_{i,c} + \epsilon}{\sum_i p_{i,c} + \sum_i g_{i,c}+\epsilon}$$

**Backpropagation**:
$$\nabla \mathcal{L}=\nabla \mathcal{L}_{\text{CE}}+\nabla \mathcal{L}_{\text{Dice}}$$

**Effect**: CE enforces per-pixel accuracy, Dice enforces global overlap.

### Intersection over Union (IoU) Metric

Intersection over Union = $$\text{IoU}(G, P) = \frac{|G \cap P|}{|G \cup P|} = \frac{|G \cap P|}{|G| + |P| - |G \cap P|}$$

Where:
- $|G \cap P|$: The number of pixels where both the prediction and ground truth are positive (Area of Overlap)
- $|G \cup P|$: The total number of pixels covered by either the prediction or the ground truth (Area of Union)
- $|G| + |P| - |G \cap P|$: This expands the union to show that it consists of the sum of both areas minus the intersection (to avoid double-counting)

Range: $[0, 1]$
- $0$: Indicates no overlap between the prediction and the ground truth
- $1$: Indicates a perfect match between the prediction and the ground truth

## Mathematical Data Preprocessing

### Normalization

Each input channel is normalized using:
```
normalized_img = (input_img - mean) / std
```

With standard ImageNet normalization values:
- Mean: [0.485, 0.456, 0.406]
- Std: [0.229, 0.224, 0.225]

### Data Augmentation Transformations

- Horizontal flip with probability 0.5
- Random brightness and contrast adjustments
- Random cropping
- Resize operations

## Training Process

### Optimization Algorithm

The model uses the Adam optimizer with the following mathematical formulation:

For parameters θ, gradient ∇f_t(θ), and learning rate α:
```
m_t = β₁m_{t-1} + (1-β₁)∇f_t(θ)
v_t = β₂v_{t-1} + (1-β₂)(∇f_t(θ))²
θ_{t+1} = θ_t - α·m_t/(√(v_t) + ε)
```

Where:
- m_t is the first moment estimate
- v_t is the second moment estimate
- β₁, β₂ are exponential decay rates
- ε is a small constant to prevent division by zero

### Learning Rate Schedule

The model uses a ReduceLROnPlateau scheduler that reduces the learning rate when validation loss plateaus:
```
if val_loss >= best_loss - min_delta:
    patience_counter += 1
    if patience_counter >= patience:
        lr = lr * factor
```

## Model Training part 1:
<img src = './imgs/image copy 7.png'>

<img src = './imgs/image copy 8.png'>

---

## Model Training part 2:
Backbone: "efficientnet-b1"
encoder weight: "imagenet"

<img src = "./imgs/Screenshot from 2026-01-01 09-23-56.png">
<img src = "./imgs/image copy 9.png">

---

## Model Training part 3:
Since the model shows great overfitting now changing the approach from Backbone.

Encoder: EfficientNet-B1

Batch size: 16

Optimizer: AdamW, weigth decay

LR: 2e-4

Loss: Dice + CE

Augmentation: strong

Scheduler: ReduceLROnPlateau (monitor val loss)


But this did not work:

<img src = 'imgs/Screenshot from 2026-01-01 13-57-48.png'>
<img src = 'imgs/Screenshot from 2026-01-01 14-15-00.png'>

---
## Model Training part 4:

Encoder: EfficientNet-B1

Batch size: 16

Optimizer: AdamW, weigth decay

LR: 2e-4

Loss: Dice + Focal

Augmentation: strong

Scheduler: ReduceLROnPlateau (monitor val loss)

Decoder Dropout: 0.2

<img src = './imgs/image copy 10.png'>

---
## Model Training part 5:

Encoder: EfficientNet-B7

Batch size: 8

Optimizer: AdamW, weigth decay

LR: 2e-4

Loss: Dice + Focal

Augmentation: strong

Scheduler: ReduceLROnPlateau (monitor val loss)

Decoder Dropout: 0.2

<img src = './imgs/image copy 11.png'>

## Model Trainig part 6:

**Encoder:** resnet18

**Batch size:** 8 (accumulation 4 → effective 32)

**Optimizer:** AdamW, weight decay 1e-4, LR 2e-4 → 5e-5 after unfreeze

**Loss:** Dice + Focal (0.5 each)

**Augmentation:** strong

**Scheduler:** ReduceLROnPlateau (val loss)

**Decoder dropout:** 0.2

**Freeze:** encoder 5 epochs, then unfreeze

**Early stopping:** patience 10 epochs

**Logging:** TensorBoard + tqdm

<img src = './imgs/image copy 12.png'>

## Model Deploying using FastAPI and Streamlit UI

<img src = './imgs/image copy 3.png'>
<!-- <img src = './imgs/image copy 4.png'> -->
<img src = './imgs/image copy 5.png'>
<img src = './imgs/image copy 6.png'>

## Model Result with best trained:

Mean test IoU: 0.478

<img src = './imgs/image copy 13.png'>