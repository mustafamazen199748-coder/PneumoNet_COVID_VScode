# 🫁 PneumoNet-COVID: An Intelligent System for Classifying COVID-19 Chest X-rays

![Python](https://img.shields.io/badge/Python-3.12%2B-blue?style=for-the-badge&logo=python) ![ONNX](https://img.shields.io/badge/Model-ONNX-brightgreen?style=for-the-badge) ![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?style=for-the-badge&logo=fastapi) ![Docker](https://img.shields.io/badge/Deploy-Docker-2496ED?style=for-the-badge&logo=docker) ![Task](https://img.shields.io/badge/Task-Medical%20Imaging%20Classification-orange?style=for-the-badge)

> ⚠️ **Educational project.** This model is not a medical device and must not be used for diagnosis.

---

## 📖 Problem Description

**COVID-19** was not merely a passing health crisis, but an epidemic storm that struck the world with astonishing silence and speed. This virus primarily targets the respiratory system, turning the lungs—the primary source of life—into a battlefield where the infection can progress from mild symptoms to severe pneumonia and life-threatening respiratory failure, especially among the elderly and those with chronic diseases.

In the midst of this pandemic, **Chest X-rays** emerged as an indispensable medical eye; they are fast, widely available in most healthcare facilities, and clearly reveal the footprints left by the virus in lung tissues, such as opacities and widespread inflammation. However, the real challenge was not in capturing the image, but in reading it. Imagine an exhausted radiologist standing before an endless queue of hundreds of daily images, tasked with distinguishing the subtle differences between a healthy lung and an infected one under the pressure of time and human fatigue—where a delay of a few minutes in diagnosis or an unintended mistake could make a decisive difference in a patient's life.

From here, the idea of the **PneumoNet-COVID** project was born as a bridge connecting medicine and artificial intelligence. The solution lies in building an integrated intelligent model that acts as an ultra-fast medical assistant; it receives X-ray images as 8-bit PNG or JPEG files, analyzes them, and scans their hidden patterns in record time, providing an immediate result that helps the doctor make the right decision and relieves them of the exhausting burden of routine screening so they can focus on critical cases.

---

## 📊 Data (Dataset)

To ensure that the intelligent model learns from realistic and diverse medical examples, we relied on the **COVID-19 Radiography Database**, one of the most well-known and trusted research datasets in this field, obtained via **Kaggle**:

* 🔗 **Dataset Link:** [COVID-19 Radiography Database - Kaggle](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database/data)

---

## 🗂️ Files Used from the Original Data

The original database includes several classifications, but to focus accurately on the task of distinguishing between infected and healthy cases, two main categories of images were selected:

| Folder Name (Class) | Number of Images | Medical Description |
| :--- | :---: | :--- |
| **`COVID`** | **3,616** | Chest X-ray images of lungs infected with COVID-19, allowing the model to learn the distinctive patterns and signs of viral inflammation. |
| **`Normal`** | **10,192** | Chest X-ray images of completely healthy lungs, serving as the primary reference against which the model measures the normal state. |

---

## 💻 Project Files

The programming work of the project is organized into an integrated structure that takes the idea from the stage of experimentation and exploration to the stage of production and deployment via a ready-to-run container:

```text
PneumoNet_COVID_VScode/
├── notebook_PneumoNet-COVID.ipynb              # Research lab, preprocessing, and hyperparameter tuning
├── train_PneumoNet_COVID_.py                   # Final training, testing, and model export
├── final_model.onnx                            # The final model (112 MB, not stored in Git, see "How to Run")
├── predict_covid_classifier_convnext_tiny.py   # Prediction service via FastAPI and ONNX Runtime
├── requirements.txt                            # Dependencies of the prediction service
├── requirements-train.txt                      # Dependencies of the training script
├── Dockerfile                                  # Docker container setup to run the project
├── .dockerignore                               # Files allowed into the Docker build
├── COVID Test_image.png                        # Screenshot of the API page
├── COVID Test_image_2.png                      # Screenshot of a prediction result
├── .gitignore                                  # Ignoring unnecessary files in the repository
└── README.md                                   # Documentation file
```

---

### 1. `notebook_PneumoNet-COVID.ipynb`

This file represents the integrated research laboratory of the project and consists of the following stages:

#### `Obtaining data`

Setting up the programming environment, fetching the X-ray database from its source, and defining the paths of the main folders for the `COVID` and `Normal` classes in preparation for starting the analysis.

#### `Custom Dataset Class`

Building a custom dataset class (`Custom Dataset`) that organizes the process of reading X-ray images from disk, linking each image to its correct medical classification (`Label`), and preparing them for efficient loading during training.

#### `Simple Preprocessing`

Applying basic initial preprocessing steps to the images to ensure their input readiness, such as unifying dimensions and converting them into numerical tensors (`Tensors`) compatible with the neural network.

#### `split Data`

In this crucial stage, the database was cleaned of any **duplicate images** to ensure no data leakage (`Data Leakage`) and guarantee the integrity of the evaluation. Then, the total images were split into two main groups:

* **Training and Validation Set (`split_root`):** Includes **11,761 images** (9,408 for training and 2,353 for validation), after removing **47 duplicate images**, used to train the model and select its best parameters.
* **Final Test Set (`holdout_root`):** Includes **2,000 completely isolated images**, used to measure the real-world performance of the model on data it has never seen before.

#### `EDA` (Exploratory Data Analysis)

Checking data quality and discovering any hidden biases before starting training; **300 random images from each class** were selected and converted into numerical matrices to calculate the following metrics:

* **Width and Height (`width, height`):** To verify the unification of all image dimensions using the `Counter` tool.
* **Mean Intensity (`mean_intensity`):** To measure the degree of brightness or darkness of the image.
* **Standard Deviation (`std_intensity`):** To measure the level of contrast (`Contrast`) and internal image details.
* **Statistical Output:** Displaying a comparative table between the classes containing the basic statistical values (`mean`, `std`, `min`, `max`), to determine if there are clear numerical differences in imaging characteristics between healthy and infected lungs.
* **Detecting Exact Duplicates:** Programmatically verifying that the data is free of exact matches between images.

This stage also includes **plotting brightness distribution to detect deceptive "Shortcuts"** via the code:

```python
plt.hist(df_stats[df_stats['class'] == cls]['mean_intensity'], bins=30, alpha=0.6, label=cls)
```

* **Function:** Plots two overlapping histograms to compare the distribution of mean intensity between the `COVID-19` and `Normal` classes.
* **How to read the result:**
  * **Large overlap between the two curves (Good ✅):** Means that brightness alone does not separate the two classes. Other shortcuts, such as text markers or the image source, are still possible.
  * **Clear separation between the two curves (Dangerous ⚠️):** Warns of a deceptive shortcut (`Shortcut`); the model might learn to classify images based solely on brightness level (e.g., light images = Class A, dark images = Class B), which artificially inflates accuracy but leads to complete failure in real-world use.

#### `DataLoaders`

Initializing the final data loaders (`DataLoaders`) to feed the model with images in organized batches (`Batches`) during the training, validation, and testing stages, accelerating mathematical operations and improving memory consumption efficiency.

#### `Build Model`

Building and preparing the deep neural network architecture, where the classification head was customized by **adding a single hidden layer containing 100 neurons**, enabling the model to extract fine features to distinguish between infected and healthy states.

#### `Training Cell`

Conducting comprehensive training experiments to search for the best combination of hyperparameters (`Hyperparameters`) by testing the following values:

* **Learning Rates (`learning_rates`):** `[0.001, 0.0001]`
* **Drop Rates (`droprates`):** `[0.2, 0.4, 0.6]` to prevent overfitting (`Overfitting`).
* **Number of Epochs (`num_epochs`):** `25` epochs.

> **Handling Class Imbalance:** Since the number of healthy lung images (`Normal`) exceeds infected ones (`COVID-19`) by about **3 times**, the model might naturally be biased toward predicting the more common class ("Normal"). To solve this sensitive medical issue, weighted loss functions were applied to make the **cost of an error in diagnosing a `COVID-19` image more expensive**, forcing the model to pay extra attention to detecting infected cases and not missing them.

---

### 2. `train_PneumoNet_COVID_.py`

This file represents the final production line; it performs the following:

* Relies on the best parameters reached in the Notebook file to conduct the full and comprehensive training of the model.
* **Tests the model** on the isolated test dataset (`holdout_root`), which totaled **2,000 images**, to ensure its efficiency and accuracy on data it did not see during training or validation.
* **Saves and exports the model** in **`ONNX`** format under the name **`final_model.onnx`**.

> **Why ONNX format?** Exporting the model as `final_model.onnx` makes it lightweight, ultra-fast in inference (`Inference`), and independent of the training environment; making it easy to serve from any application that supports ONNX Runtime.

---

### 3. `predict_covid_classifier_convnext_tiny.py`

This file represents the inference gateway and actual operation of the model, and includes the following steps:

* **Loading the Model:** Loading the final model in `ONNX` format using the **`onnxruntime`** library to achieve maximum speed and efficiency in prediction.
* **Image Preprocessing:** Building a custom function to preprocess X-ray images and prepare them to match input requirements before passing them to the model.
* **Interactive API (`FastAPI`):** Using the **FastAPI** framework to create a web service that allows testing the model directly by uploading chest X-ray images and getting the immediate classification result.
* **Testing on Independent External Data:** To verify the model's ability to generalize in different environments, it was tested on an external set of images from **Kaggle** completely different from the images used in training, validation, and testing:
  * 🔗 **External Test Set Link:** [COVID-19 Image Dataset - Kaggle](https://www.kaggle.com/datasets/pranavraikokte/covid19-image-dataset)

---

### 4. Repository and Container Setup (`.gitignore` and `Docker`)

* **`.gitignore`:** Created to exclude temporary files and large data folders from the project repository, keeping it clean and organized.
* **`Docker` Container:** An integrated container was built using **Docker** containing all necessary files and dependencies to run the model and API smoothly on any machine without environment compatibility issues.

---

## 🚀 How to Run and Test

1. **Get the Project:**

   ```bash
   git clone https://github.com/mustafamazen199748-coder/PneumoNet_COVID_VScode.git
   cd PneumoNet_COVID_VScode
   ```

2. **Get the Model:** `final_model.onnx` (112 MB) is not stored in Git. Generate it in the project folder by running the training script (a GPU is recommended):

   ```bash
   pip install -r requirements-train.txt
   python train_PneumoNet_COVID_.py
   ```

3. **Build the Docker Image:**

   ```bash
   docker build -t pneumonet .
   ```

4. **Run the Docker Container:**

   ```bash
   docker run -it --rm -p 8080:8000 pneumonet
   ```

5. **Test the Model via the Interactive Interface:** After running the container, open the following link in your browser to upload chest X-ray images and test the model:

   * 🔗 **<http://localhost:8080/docs>**

---

### Local Execution Steps (Optional)

* **Create and Activate a Virtual Environment** (Python 3.12 or newer):

  ```bash
  python -m venv .venv
  # Windows (PowerShell)
  .venv\Scripts\Activate.ps1
  # Linux / macOS
  source .venv/bin/activate
  ```

* **Run the Prediction Service without Docker** (needs `final_model.onnx` in the project folder):

  ```bash
  pip install -r requirements.txt
  uvicorn predict_covid_classifier_convnext_tiny:app --port 8000
  ```

  Then open <http://localhost:8000/docs>.

* **Install the Training Dependencies** (before running the notebook or the training script):

  ```bash
  pip install -r requirements-train.txt
  ```

* **Explore Experiments:** Open `notebook_PneumoNet-COVID.ipynb` using Jupyter Notebook or Google Colab to view preprocessing steps, exploratory data analysis, and parameter comparison results.
* **Final Training and Model Generation:** To train the model using the best parameters and export `final_model.onnx`, execute the following command:

  ```bash
  python train_PneumoNet_COVID_.py
  ```
