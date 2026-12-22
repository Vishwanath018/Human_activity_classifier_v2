# Human Activity Classification Using Deep Learning

## About the Project

This project focuses on recognising whether a person is standing or walking using images and video.

I built the classification model using MobileNetV2. To extend it to video, I integrated YOLO11 for detecting people and ByteTrack for tracking them across frames.

The idea is simple: detect people in a video, follow their movement and predict whether each person is standing or walking. The predictions are displayed directly on the video along with each person's tracking ID and activity score.

## Activities Covered

The model identifies two activities:

- Standing (Static)
- Walking

## Technologies Used

- **Python** – Main programming language.
- **PyTorch** – Used to build and train the classification model.
- **MobileNetV2** – Used for classifying standing and walking images.
- **YOLO11** – Used to detect people in video frames.
- **ByteTrack** – Used to track people across frames.
- **OpenCV** – Used for reading, processing and saving videos.
- **Torchvision** – Used for image preprocessing and model loading.
- **NumPy** – Used for numerical operations.
- **Scikit-learn** – Used to evaluate the model.
- **Matplotlib** – Used to visualise training and evaluation results.

## How the Project Works

The project combines three main components.

### 1. Activity Classification – MobileNetV2

I used MobileNetV2 as the image classification model. It starts with pretrained ImageNet weights, which provide useful image features.

Instead of training the entire network from scratch, I kept the feature extraction layers frozen and replaced the original classification layer with a custom classification head for the two activities.

The classification head contains a dropout layer with a probability of 0.3 and a fully connected layer that produces the two class outputs.

### 2. Person Detection – YOLO11

For video input, the system first detects people in each frame using YOLO11.

Once a person is detected, the system extracts the corresponding bounding box and passes the cropped image to the classification model.

### 3. Person Tracking – ByteTrack

Detecting a person in every frame is not enough because the system also needs to recognise the same person across different frames.

I used ByteTrack to maintain tracking IDs. These IDs help the system follow each person's movement over time.

### Combining Classification and Movement

The final activity prediction uses information from both the classification model and the tracking process.

The system maintains recent classification scores for each person and averages them over time. It also calculates movement using the person's tracked positions.

These two sources of information are combined to decide whether the person is standing or walking. This helps make the video predictions more consistent.

## Dataset

I organised the dataset into two categories: standing and walking.

The training and validation distribution is:

| Activity | Training Images | Validation Images |
|---|---:|---:|
| Standing | 80 | 20 |
| Walking | 80 | 20 |
| **Total** | **160** | **40** |

The original collected images are kept separately in the `data/source` directory.

### Image Preprocessing

Before training, all images are resized to 224 × 224 pixels.

I applied the following transformations to the training images:

- Random horizontal flipping.
- Random rotation up to 10 degrees.
- Brightness adjustment.
- Contrast adjustment.
- ImageNet normalisation.

These transformations expose the model to slightly different versions of the training images.

Validation images are resized and normalised without random augmentation.

## Training Details

The following configuration was used for training:

| Parameter | Value |
|---|---|
| Model | MobileNetV2 |
| Pretrained Weights | ImageNet |
| Number of Classes | 2 |
| Input Size | 224 × 224 |
| Batch Size | 8 |
| Epochs | 15 |
| Learning Rate | 0.0001 |
| Optimizer | AdamW |
| Loss Function | CrossEntropyLoss |
| Scheduler | ReduceLROnPlateau |
| Weight Decay | 0.01 |
| Random Seed | 42 |
| Execution Device | CPU |

During training, I monitored the validation loss and saved the checkpoint with the lowest validation loss.

The trained model is saved at:

`models/best_model.pth`

## Model Evaluation

After training, I evaluated the model using the 40 images in the validation dataset.

The current validation accuracy is **57.50%**.

### Classification Results

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Standing | 0.59 | 0.50 | 0.54 | 20 |
| Walking | 0.57 | 0.65 | 0.60 | 20 |
| **Overall Accuracy** | | | **0.57** | **40** |

I also generated a confusion matrix and a training history graph to understand the model's performance.

The results show that the classification model still has room for improvement, particularly in recognising standing images.

## Running the Project

### 1. Create a Virtual Environment

```bash
python -m venv venv
```

### 2. Activate the Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install the Required Packages

```bash
pip install -r requirements.txt
```

Make sure the required model weights are available in the project directory.

### 4. Train the Model

```bash
python src/train.py
```

### 5. Evaluate the Model

```bash
python src/evaluate.py
```

### 6. Run Activity Recognition on a Video

```bash
python src/detect_track_activity.py --source data/demo_videos/walking_new.mp4 --output outputs/predictions/final_demo.mp4
```

### 7. Run Using a Webcam

```bash
python src/detect_track_activity.py --source 0 --output outputs/predictions/webcam_demo.mp4
```

Press `Q` to stop video processing.

## Project Structure

```text
human-activity-classifier/
|
+-- data/
|   +-- train/
|   |   +-- standing/
|   |   +-- walking/
|   |
|   +-- validation/
|   |   +-- standing/
|   |   +-- walking/
|   |
|   +-- source/
|   +-- demo_videos/
|
+-- models/
|   +-- best_model.pth
|   +-- best_model_large.pth
|
+-- outputs/
|   +-- graphs/
|   |   +-- confusion_matrix.png
|   |   +-- training_history.png
|   |
|   +-- predictions/
|
+-- src/
|   +-- config.py
|   +-- dataset.py
|   +-- model.py
|   +-- train.py
|   +-- train_large.py
|   +-- evaluate.py
|   +-- detect_track_activity.py
|   +-- temporal_activity.py
|   +-- inspect_videos.py
|   +-- preview_videos.py
|   +-- preview_final_demos.py
|   +-- create_contact_sheet.py
|   +-- split_dataset.py
|   +-- download_demo_videos.py
|   +-- download_fresh_videos.py
|   +-- download_standing_video.py
|
+-- Human_Activity_Final_Demo.mp4
+-- webcam_test.py
+-- requirements.txt
+-- README.md
+-- PROJECT_REPORT.md
+-- DEMO_SCRIPT.md
+-- yolo11n.pt
+-- yolo11n-pose.pt
+-- .gitignore
```

## Limitations and Future Improvements

While working on this project, I identified a few areas that could be improved.

- The current classification dataset is relatively small.
- Classification accuracy can be improved by adding more varied training images.
- Different lighting conditions and camera angles may affect predictions.
- Camera movement and tracking errors can influence movement-based classification.
- Tracking multiple people in crowded scenes can be challenging.

Some improvements I would like to explore in the future include:

- Increasing the size and diversity of the dataset.
- Improving classification accuracy through further training and tuning.
- Testing the system under different lighting and camera conditions.
- Improving tracking consistency when multiple people appear in a frame.
- Exploring temporal models for better activity recognition.

## Conclusion

Building this project gave me an opportunity to work with image classification, person detection, tracking and video processing in one application.

MobileNetV2 handles activity classification, YOLO11 detects people, and ByteTrack follows their movement across video frames.

The project currently recognises standing and walking activities and demonstrates the predictions on video footage. Although the classification performance can be improved, the complete pipeline provides a good foundation for further development.