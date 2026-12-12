# OBEX viva preparation notes (Roman Urdu)

Ye notes project ke concepts aur implementation ko simple alfaaz mein explain karne ke liye hain. Model ke output ko medical diagnosis ke taur par present na karein.

## Project overview

- **OBEX kya hai?** OBEX ek educational brain MRI image-classification prototype hai. Ye MRI image ko chaar dataset labels mein classify karta hai: Glioma, Meningioma, Pituitary Tumor, aur No Tumor.
- **Project ka objective?** Data audit, duplicate-safe split, deep-learning model training, held-out evaluation, Grad-CAM inspection, aur Streamlit dashboard ko ek workflow mein lana.
- **Kya ye doctor ko replace karta hai?** Nahi. Model clinically validated nahi hai. Iska output medical diagnosis ya treatment decision ke liye use nahi hona chahiye.

## Dataset aur preprocessing

- **Dataset audit:** Supplied archive mein 10,417 readable files the, lekin SHA-256 se 7,470 unique exact contents mile. 2,947 extra copies duplicates the.
- **SHA-256 kyun?** File bytes ka hash nikalta hai. Same bytes wali copies ko identify karke split se pehle ek group mein rakha ja sakta hai.
- **Kya hash near-duplicates pakarta hai?** Nahi. Resize, crop, compression ya slight changes wali similar images ke hashes different ho sakte hain.
- **Image size 224 × 224 kyun?** Model ko consistent input shape dene aur EfficientNetB0 configuration ke saath match karne ke liye.
- **RGB conversion kyun?** Model ko consistent three-channel input dene ke liye.
- **Data augmentation kya hai?** Training images par random rotation, zoom aur contrast changes apply karke model ko variation dikhana. Validation/test par augmentation apply nahi hoti.
- **Split sizes?** 5,228 train, 1,121 validation, aur 1,121 test images.
- **Patient-level split confirm hai?** Nahi. `client_*` folder names patient IDs ka proof nahi hain.

## Deep learning concepts

- **AI / ML / Deep Learning:** AI broad field hai; ML data se patterns seekhta hai; deep learning neural-network layers se complex patterns seekhta hai.
- **Neuron, weights, bias:** Neuron input values ko weights ke saath combine karta hai; bias additional adjustment hota hai. Training weights/bias update karti hai.
- **Forward pass:** Input image model se guzarti hai aur chaar output scores milte hain.
- **Loss:** Prediction aur correct label ke darmiyan error ko quantify karta hai.
- **Backpropagation:** Loss ke gradients calculate karke model weights update karne mein madad karta hai.
- **Convolution/kernel/feature map:** Kernel image par slide karta hai aur local patterns detect karta hai; output feature map hota hai.
- **Pooling:** Feature map ka spatial size reduce karta hai; computation kam hoti hai lekin detail bhi lose ho sakti hai.
- **ReLU:** Negative activations ko zero karta hai aur non-linearity introduce karta hai.
- **Dense layer:** Learned features ko combine karke final class scores produce karti hai.
- **Dropout:** Training ke waqt kuch activations randomly off karta hai taake overfitting reduce karne mein madad mile.
- **Softmax:** Four output values ko sum-one score distribution mein convert karta hai. Ye calibrated medical probabilities nahi hain.
- **Epoch/batch/learning rate:** Epoch training data ka ek complete pass; batch samples ka group; learning rate weight update ka step size.

## Models

- **Baseline CNN:** OBEX ka simple reference model; three convolution blocks ke baad global average pooling, dropout aur four-class output.
- **Transfer learning:** Pehle se trained network ke learned visual features ko new task par reuse karna.
- **EfficientNetB0:** Project ka selected model. ImageNet-pretrained backbone se start kiya gaya; classification head train aur fine-tuning workflow available hai.
- **Validation set:** Model choices aur hyperparameters compare karne ke liye.
- **Test set:** Final held-out estimate ke liye; model selection ke liye repeatedly use nahi karna chahiye.

## Evaluation

- **Accuracy:** Total predictions mein se correct predictions ka fraction.
- **Precision:** Kisi class ki predicted examples mein se kitni asal mein us class ki hain.
- **Recall:** Asal class examples mein se kitni correctly identify hui.
- **F1-score:** Precision aur recall ka harmonic mean.
- **Confusion matrix:** Rows actual labels aur columns predicted labels ko show karti hain.
- **Project result:** Test accuracy 87.60%, yani 1,121 mein se 982 correct.
- **Weakest recall:** Meningioma recall 0.653. Iska matlab test set ke Meningioma examples mein model ne baqi classes ke muqable mein kam fraction correctly identify kiya.
- **Kya 87.60% clinical accuracy hai?** Nahi. Ye sirf available held-out dataset par measured result hai.

## Grad-CAM and dashboard

- **Grad-CAM kya karta hai?** Target class ke gradients aur convolution feature maps se heatmap banata hai jo score se associated image regions highlight karta hai.
- **Kya Grad-CAM tumor segmentation hai?** Nahi. Ye exact tumor boundary ya diagnosis prove nahi karta.
- **Dashboard pages?** Overview, MRI Analysis, About & Limitations.
- **History kaise kaam karti hai?** Analysis metadata `data/app_state.json` mein aur original/Grad-CAM images `data/app_history_images/` mein local save hoti hain. Maximum 100 records retain hote hain.
- **History row click par kya hota hai?** Selected saved result aur images restore hoti hain; model inference dobara run nahi hota.
- **Exports?** CSV, JSON, aur ZIP. ZIP mein metadata aur available original/Grad-CAM images hoti hain.

## Common viva questions

1. **Why CNN for MRI images?** Images spatial structure rakhti hain; convolution filters local patterns learn karte hain.
2. **Why remove exact duplicates before splitting?** Taake same byte-identical image train aur test dono mein aa kar evaluation ko artificially inflate na kare.
3. **Why keep test data untouched?** Final performance estimate ko model-selection decisions se independent rakhne ke liye.
4. **Why is accuracy alone insufficient?** Class imbalance aur per-class errors hide ho sakte hain; precision, recall, F1 aur confusion matrix bhi dekhni chahiye.
5. **What does 0.653 Meningioma recall indicate?** Test split ke Meningioma samples mein 65.3% correctly detected hue; ye improvement area hai.
6. **What does Grad-CAM prove?** Ye sirf model score se associated regions visualize karta hai; diagnosis ya segmentation prove nahi karta.
7. **Why are scores not medical probabilities?** Calibration aur clinical validation establish nahi hui.
8. **What are the main limitations?** Dataset provenance/license unresolved, patient-level split unverified, near-duplicates not fully assessed, external validation absent, and clinical validation absent.
9. **Why local persistent history?** User ko refresh/restart ke baad saved analyses restore aur export karne ke liye; is liye local files ko secure rakhna zaroori hai.
10. **Can OBEX be used by a hospital for diagnosis?** Is current project evidence ke basis par nahi.
