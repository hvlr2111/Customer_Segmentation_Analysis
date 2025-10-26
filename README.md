# Customer Segmentation using Unsupervised Machine Learning 🛍️

## 📊 Project Overview

This project focuses on **customer segmentation** for a business using customer purchase and demographic data. Customer segmentation involves grouping customers based on shared characteristics, behaviors, and preferences. By identifying distinct customer groups, businesses can tailor marketing strategies, personalize offers, and improve overall customer engagement and profitability. This project utilizes the K-Means clustering algorithm, an unsupervised machine learning technique, to achieve this segmentation.

## 🎯 Objectives

* **Analyze** customer data to understand different features and patterns.
* **Preprocess** the dataset by handling missing values, encoding categorical variables, and engineering relevant features.
* **Build and Train** a K-Means clustering model to group similar customers.
* **Determine** the optimal number of clusters using the Elbow Method.
* **Visualize** the resulting customer segments using t-SNE dimensionality reduction.
* Provide a foundation for **actionable insights** into customer behavior.

## 🛠️ Tech Stack

* **Programming Language:** Python
* **Libraries:**
    * `pandas`, `numpy` (Data Manipulation)
    * `matplotlib`, `seaborn` (Data Visualization)
    * `scikit-learn` (Machine Learning: Preprocessing, Clustering, Dimensionality Reduction)

## 📁 Dataset

* **File:** `customer_details.csv` (included in this repository)
* **Description:** The dataset contains information about 2,216 customers (after cleaning), including:
    * **Demographics:** `Year_Birth`, `Education`, `Marital_Status`, `Income`, `Kidhome`, `Teenhome`
    * **Spending Patterns:** `MntWines`, `MntFruits`, `MntMeatProducts`, `MntFishProducts`, `MntSweetProducts`, `MntGoldProds`
    * **Purchase Behavior:** `NumDealsPurchases`, `NumWebPurchases`, `NumCatalogPurchases`, `NumStorePurchases`, `NumWebVisitsMonth`
    * **Promotional Acceptance:** `AcceptedCmp1` - `AcceptedCmp5`, `Response`
    * **Other:** `Recency`, `Complain`
* **Goal:** Segment customers based on these features (unsupervised learning).

## 🔬 Methodology & Steps

1.  **Data Loading & Initial Exploration:**
    * Loaded the `customer_details.csv` dataset using pandas.
    * Inspected data structure (`.head()`, `.shape()`).
    * Checked data types and non-null counts (`.info()`).
    * Generated descriptive statistics (`.describe()`).

2.  **Data Preprocessing & Cleaning:**
    * **Handled Missing Values:** Rows with missing 'Income' values were dropped.
    * **Feature Engineering:** The `Dt_Customer` column was split into `day`, `month`, and `year` features.
    * **Dropped Irrelevant Features:** `Z_CostContact`, `Z_Revenue` (due to zero variance), and the original `Dt_Customer` column were removed.

3.  **Exploratory Data Analysis (EDA):**
    * Identified categorical (`object`) and numerical (`float`, `int`) columns.
    * Visualized distributions of categorical features (`Education`, `Marital_Status`) using count plots.
    * Analyzed the relationship between categorical features and campaign `Response` using grouped count plots.
    * Checked value counts for `Marital_Status`.

4.  **Data Transformation:**
    * **Encoded Categorical Variables:** `Education` and `Marital_Status` were converted to numerical format using `LabelEncoder`.
    * **Correlation Analysis:** A heatmap was generated to visualize features with high correlation (> 0.8).
    * **Feature Scaling:** All features were standardized using `StandardScaler` to bring them to a similar scale, essential for the distance-based K-Means algorithm.

5.  **Dimensionality Reduction & Visualization (t-SNE):**
    * `t-SNE` was applied to the **scaled data** to reduce its dimensionality to 2 components for visualization purposes.
    * An initial scatter plot of the t-SNE output was generated.

6.  **Model Building & Training (K-Means):**
    * **Elbow Method:** Applied to the **scaled data** for k=1 to 10 to find the optimal number of clusters. The plot indicated an "elbow" at **k=3**.
    * **Algorithm:** K-Means clustering was chosen for its simplicity and efficiency in partitioning data into k groups.
    * The K-Means model was trained on the **scaled data** with `n_clusters=3`.

7.  **Model Evaluation & Visualization:**
    * Cluster labels (`segments`) were predicted for each data point using the trained K-Means model.
    * The final customer segments were visualized on a scatter plot using the 2D t-SNE results, with points colored by their assigned cluster label.

## 📈 Results

* The Elbow Method suggested **3** as the optimal number of customer clusters.
* The K-Means algorithm successfully partitioned the customers into 3 distinct segments based on the scaled feature data.
* The t-SNE visualization clearly shows the separation of the three identified clusters.

## 🚀 How to Run

1.  **Clone this repository:**
    ```bash
    git clone <your-repo-link>
    ```
2.  **Navigate to the project directory:**
    ```bash
    cd <your-repo-directory>
    ```
3.  **Install the required libraries:**
    ```bash
    pip install -r requirements.txt
    ```
4.  Ensure the `customer_details.csv` file is in the same directory as the notebook.
5.  Run the Jupyter Notebook `Customer_Segmentation.ipynb` cell by cell.

## 📝 Future Work

* **Segment Profiling:** Perform a detailed analysis of each segment's characteristics (e.g., average income, spending, demographics) to create customer personas.
* **Algorithm Comparison:** Experiment with other clustering algorithms like DBSCAN or Hierarchical Clustering.
* **Feature Importance:** Explore techniques to identify which features were most influential in forming the clusters.
* **Deployment:** Potentially deploy the segmentation logic or insights dashboard.

## 👤 Author

* **H.V.L.Ranasinghe**
* **LinkedIn:** https://www.linkedin.com/in/lakshika-ranasinghe-1404ab34a/
