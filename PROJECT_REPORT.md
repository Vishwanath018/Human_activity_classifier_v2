\# PROJECT REPORT

\# Human Activity Classification Using Deep Learning



\## 1. Introduction



Human activity recognition is an important application of computer vision. It involves identifying human activities from images or video footage.



In this project, I developed a system that recognises two activities: Standing (Static) and Walking. The system uses a deep learning-based image classification model and combines it with person detection and tracking to perform activity recognition on video streams.



MobileNetV2 is used for image classification, YOLO11 detects people, and ByteTrack tracks their movement across video frames.



The main goal was to develop a working system that can identify these two activities and demonstrate its predictions on video input.



\## 2. Problem Statement



Develop a deep learning model to classify human activity into two categories:



\- Standing (Static)

\- Walking



Use a dataset containing approximately 100 images per class for training and validation. Demonstrate the model's inference on a video stream.



\## 3. Project Objectives



The main objectives of this project are:



\- Develop a model to classify standing and walking activities.

\- Prepare and organise a labelled image dataset.

\- Train and validate the classification model.

\- Detect people in video frames.

\- Track people across consecutive frames.

\- Combine image classification and movement information for activity recognition.

\- Demonstrate the system using recorded videos and webcam input.



\## 4. Technologies Used



| Technology | Application |

|---|---|

| Python | Main programming language |

| PyTorch | Model development and training |

| Torchvision | Image preprocessing and pretrained models |

| MobileNetV2 | Activity classification |

| YOLO11 | Person detection |

| ByteTrack | Person tracking |

| OpenCV | Video processing |

| NumPy | Numerical operations |

| Scikit-learn | Model evaluation |

| Matplotlib | Result visualisation |



\## 5. Dataset Description



The dataset contains images belonging to two categories: standing and walking.



The images are organised into separate training and validation directories.



\### Dataset Distribution



| Activity | Training Images | Validation Images | Total |

|---|---:|---:|---:|

| Standing | 80 | 20 | 100 |

| Walking | 80 | 20 | 100 |

| \*\*Total\*\* | \*\*160\*\* | \*\*40\*\* | \*\*200\*\* |



The original collected images are stored separately in the `data/source` directory.



\### Dataset Organisation



```text

data/

|

+-- train/

|   +-- standing/

|   +-- walking/

|

+-- validation/

|   +-- standing/

|   +-- walking/

|

+-- source/

+-- demo\_videos/

```



\### Image Preprocessing



Before training, all images are resized to 224 × 224 pixels.



The following transformations are applied to training images:



\- Random horizontal flipping.

\- Random rotation up to 10 degrees.

\- Brightness adjustment.

\- Contrast adjustment.

\- ImageNet normalisation.



Validation images are resized and normalised without random augmentation.



\## 6. Model Architecture



The project uses MobileNetV2 as its image classification model.



\### 6.1 MobileNetV2



MobileNetV2 is a convolutional neural network designed to perform image classification efficiently.



I used ImageNet-pretrained MobileNetV2 weights rather than training the complete network from scratch.



The feature extraction layers are frozen, and the original classification layer is replaced with a custom classification head.



The classification head contains:



\- Dropout layer with a probability of 0.3.

\- Fully connected layer with two output classes.



The final model predicts one of the following:



1\. Standing

2\. Walking



\### 6.2 Person Detection Using YOLO11



YOLO11 is used to detect people in video frames.



It identifies the bounding boxes of people and provides the cropped person regions for activity classification.



\### 6.3 Person Tracking Using ByteTrack



ByteTrack is used to maintain the identity of detected people across video frames.



Each detected person is assigned a tracking ID. This allows the system to follow individual people and collect movement information over time.



\## 7. Training Methodology



The classification model is trained using the prepared training dataset.



The training process consists of the following steps:



1\. Load the training and validation datasets.

2\. Resize and preprocess the images.

3\. Load the pretrained MobileNetV2 model.

4\. Freeze the feature extraction layers.

5\. Replace the original classification layer.

6\. Train the custom classification head.

7\. Calculate training and validation loss.

8\. Save the checkpoint with the lowest validation loss.



\### Training Configuration



| Parameter | Value |

|---|---|

| Model | MobileNetV2 |

| Pretrained Weights | ImageNet |

| Number of Classes | 2 |

| Input Image Size | 224 × 224 |

| Batch Size | 8 |

| Epochs | 15 |

| Learning Rate | 0.0001 |

| Optimizer | AdamW |

| Loss Function | CrossEntropyLoss |

| Scheduler | ReduceLROnPlateau |

| Weight Decay | 0.01 |

| Random Seed | 42 |

| Execution Device | CPU |



The trained model checkpoint is saved at:



`models/best\_model.pth`



\## 8. Model Evaluation



After training, the model was evaluated using 40 validation images.



The evaluation measures the classification performance for both activities.



\### Validation Accuracy



\*\*57.50%\*\*



\### Classification Report



| Class | Precision | Recall | F1-score | Support |

|---|---:|---:|---:|---:|

| Standing | 0.59 | 0.50 | 0.54 | 20 |

| Walking | 0.57 | 0.65 | 0.60 | 20 |

| \*\*Overall Accuracy\*\* | | | \*\*0.57\*\* | \*\*40\*\* |



The results show that the model performs better at identifying walking images than standing images in this validation run.



The evaluation script also generates a confusion matrix to show the classification results.



\### Evaluation Graphs



The following graphs are generated during training and evaluation:



\- Training and validation history graph.

\- Confusion matrix.



These graphs are stored in:



`outputs/graphs/`



\## 9. Video Inference and Activity Recognition



After training the classification model, I integrated it with YOLO11 and ByteTrack to demonstrate activity recognition on video streams.



The inference process combines image classification and movement information.



\### Processing Steps



1\. Read the input video frame by frame.

2\. Detect people using YOLO11.

3\. Track detected people using ByteTrack.

4\. Assign tracking IDs to detected people.

5\. Extract the bounding box of each person.

6\. Preprocess the cropped person image.

7\. Predict the activity using MobileNetV2.

8\. Maintain recent classification scores for each tracked person.

9\. Calculate movement using tracked person positions.

10\. Combine classification and movement scores.

11\. Display the final activity label and tracking information.



\### Output Display



The processed video displays:



\- Person bounding boxes.

\- Tracking IDs.

\- Standing or Walking labels.

\- Activity scores.

\- Total number of detected people.

\- Number of standing people.

\- Number of walking people.



The output video is saved in the predictions directory.



\## 10. Running the Project



\### Step 1: Create a Virtual Environment



```bash

python -m venv venv

```



\### Step 2: Activate the Environment



```powershell

.\\venv\\Scripts\\Activate.ps1

```



\### Step 3: Install Dependencies



```bash

pip install -r requirements.txt

```



\### Step 4: Train the Model



```bash

python src/train.py

```



\### Step 5: Evaluate the Model



```bash

python src/evaluate.py

```



\### Step 6: Run Video Inference



```bash

python src/detect\_track\_activity.py --source data/demo\_videos/walking\_new.mp4 --output outputs/predictions/final\_demo.mp4

```



\### Step 7: Run Using Webcam



```bash

python src/detect\_track\_activity.py --source 0 --output outputs/predictions/webcam\_demo.mp4

```



Press Q to stop video processing.



\## 11. Project Directory Structure



```text

human-activity-classifier/

|

+-- data/

|   +-- train/

|   +-- validation/

|   +-- source/

|   +-- demo\_videos/

|

+-- models/

|   +-- best\_model.pth

|   +-- best\_model\_large.pth

|

+-- outputs/

|   +-- graphs/

|   +-- predictions/

|

+-- src/

|   +-- config.py

|   +-- dataset.py

|   +-- model.py

|   +-- train.py

|   +-- train\_large.py

|   +-- evaluate.py

|   +-- detect\_track\_activity.py

|   +-- temporal\_activity.py

|

+-- Human\_Activity\_Final\_Demo.mp4

+-- requirements.txt

+-- README.md

+-- PROJECT\_REPORT.md

+-- DEMO\_SCRIPT.md

+-- yolo11n.pt

+-- yolo11n-pose.pt

```



\## 12. Limitations



During development, I identified a few limitations:



\- The classification dataset is relatively small.

\- The current validation accuracy leaves room for improvement.

\- Lighting conditions and camera angles may affect predictions.

\- Camera movement and tracking errors can influence movement-based classification.

\- Tracking multiple people in crowded environments can be challenging.



\## 13. Future Enhancements



Some improvements that could be explored in future versions include:



\- Increasing the number and diversity of training images.

\- Improving classification accuracy through further training and tuning.

\- Testing with different lighting conditions and camera angles.

\- Improving tracking consistency when multiple people appear.

\- Exploring temporal deep learning models for activity recognition.

\- Optimising the system for faster video processing.



\## 14. Conclusion



In this project, I developed a system to recognise two human activities: Standing and Walking.



MobileNetV2 is used for image classification, YOLO11 detects people in video frames, and ByteTrack tracks their movement across consecutive frames.



By combining classification scores with movement information, the system can assign activity labels to detected people in video footage.



Working on this project provided practical experience in image preprocessing, deep learning, model training, person detection, object tracking and video inference.



The current implementation provides a foundation for further improvements in human activity recognition.

