# Mango Leaf Disease Detection

This project is a Streamlit application that uses a deep learning model to detect diseases in mango leaves. It also includes a Gradio interface for alternative interaction.

## Features

-   **Disease Detection:** Identifies 8 different classes of mango leaf conditions (7 diseases + 1 healthy).
-   **Streamlit App:** An interactive web application for uploading images and viewing results.
-   **Gradio App:** An alternative, simple interface for model interaction.
-   **Retrainable Model:** The model can be retrained with new data.

## Setup and Usage

1.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

2.  **Download and Prepare the Dataset:**
    -   Download the "Mango Leaf Disease Dataset" from Kaggle: [https://www.kaggle.com/datasets/aryashah2k/mango-leaf-disease-dataset](https://www.kaggle.com/datasets/aryashah2k/mango-leaf-disease-dataset)
    -   Unzip the dataset into a directory (e.g., `/tmp/mango_dataset`).
    -   Run the `split_data.py` script to split the dataset into `train`, `validation`, and `test` sets:
        ```bash
        python split_data.py /tmp/mango_dataset
        ```

3.  **Train the Model:**
    -   Run the training script to retrain the `EfficientNetB0` model:
        ```bash
        python src/train.py
        ```
    -   This will save the best model to `models/best_model.keras`.

4.  **Run the Applications:**
    -   **Streamlit:**
        ```bash
        streamlit run src/app.py
        ```
    -   **Gradio:**
        ```bash
        python src/gradio_app.py
        ```

## Project Structure

-   `src/app.py`: The main Streamlit application.
-   `src/gradio_app.py`: The Gradio user interface.
-   `src/train.py`: The model training script.
-   `split_data.py`: A script to split the dataset.
-   `dataset/`: The directory where the split dataset is stored (ignored by Git).
-   `models/`: The directory where the trained model is saved.
