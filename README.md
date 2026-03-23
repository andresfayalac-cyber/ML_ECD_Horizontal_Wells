# ML Preductic ECD in Horizontal Wells
ML project for predicting Equivalent Circulating Density (ECD) in horizontal wells from surface drilling parameters. Compares Random Forest, Gradient Boosting, XGBoost, and ANN models to support real-time drilling decisions, reduce downhole sensor dependency.

## Problem description
This study demonstrates that data analytics can replace downhole instrumentation for estimating Equivalent Circulating Density (ECD) while drilling horizontal oil wells. Starting from 101165 raw records from 16 wells, 5416 surface measurements were cleaned; 4332 were used to train models, 1084 to test them, and 775 to validate generalization. The problem addressed is the extra cost of down-hole sensors required for drilling in field X; therefore, the goal was to predict ECD using routine variables (flow rate, stand-pipe pressure, Rate of Penetration, Weight on Bit, rotary speed, torque, and progress), while controlling the risks associated with formation fracture, fluid losses, and non-productive time (NPT).

## Solutions
The overall objective was to build an algorithm capable of predicting ECD in the final horizontal section (6 ⅛″) using only historical surface logs. An incremental methodological workflow was applied that involved extracting data from DBM to CSV formats, cleaning with outlier detection and handling of missing values, exploratory analysis to group variables, and selection with Stepwise Regression + VIF; Min–Max scaling. **Eight models (Linear/Ridge, Decision Tree, Random Forest, Gradient Boosting, SVM, XGBoost, ANN) were optimized through Grid Search and 5-fold cross-validation, minimizing the MSE**.

## Results
During the training and internal evaluation phase, ensemble methods significantly outperformed other algorithms, with XGBoost achieving the best results (MSE = 0.014, R² = 0.866), closely followed by Random Forest (R² = 0.860) and Gradient Boosting. The optimized Artificial Neural Network (ANN) showed moderate internal accuracy (MSE = 0.021, R² = 0.797) but struggled to generalize. In the external blind-test validation using unseen data from Wells 5 and 6, XGBoost demonstrated superior robustness, achieving an R² of 0.908 (MSE = 0.033) on Well 5 and 0.593 (MSE = 0.050) on Well 6. While Random Forest maintained decent accuracy on Well 5, its performance dropped significantly on Well 6. Conversely, the ANN exhibited severe overfitting, yielding poor and even negative R² values on the blind datasets, confirming XGBoost as the most reliable and stable model for predicting ECD in new operational scenarios.

## Project Execution

### 1. Clone the repository
```bash
git clone https://github.com/andresfayalac-cyber/ML_ECD_Horizontal_Wells.git
cd ML_ECD_Horizontal_Wells
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the full workflow

#### Data Exploration & Cleaning:
Run 01_data_understanding.ipynb and 02_eda.ipynb to clean the raw logs and visualize the physics of the well.

#### Feature Engineering:
Run 03_feature_selection.ipynb to apply the Variance Inflation Factor (VIF) and build the modeling dataset.

#### Model Training:
Run 04_modeling_ml.ipynb to optimize and train traditional ML algorithms, and 05_modeling_ann.ipynb to train the Neural Network.

#### Prediction & Validation:
Run 06_validation.ipynb to evaluate the saved models against external blind-test wells and generate the final operational Log Plots

## Project Structure
```bash
ecd_prediction_project/
│
├── data/
│   ├── raw/                    # Original exported drilling and geological data
│   ├── interim/                # Intermediate cleaned/filtered datasets
│   ├── processed/              # Final modeling datasets
│   └── external/               # External blind-test well data
│
├── notebooks/
│   ├── 01_data_understanding.ipynb     # Initial data review and quality checks
│   ├── 02_eda.ipynb                    # Exploratory data analysis
│   ├── 03_feature_selection.ipynb      # Correlation, VIF, stepwise, domain review
│   ├── 04_modeling_ml.ipynb            # RF, GB, XGBoost, SVM, Ridge, etc.
│   ├── 05_modeling_ann.ipynb           # Artificial neural network experiments
│   └── 06_validation.ipynb             # Test set and external validation
│
├── src/
│   ├── data_preparation.py     # Data loading, cleaning, filtering, scaling
│   ├── feature_engineering.py  # Feature selection and transformation logic
│   ├── train_ml_models.py      # Training pipeline for traditional ML models
│   ├── train_ann.py            # ANN training and tuning
│   ├── evaluate.py             # MSE, RMSE, R², cross-validation, blind-test checks
│   └── utils.py                # Reusable helper functions
│
├── models/
│   ├── trained/                # Saved trained models
│   └── reports/                # Hyperparameter tuning and model comparison outputs
│
├── outputs/
│   ├── figures/                # Plots, crossplots, distributions, learning curves
│   ├── tables/                 # Summary tables and performance metrics
│   └── predictions/            # Final predicted ECD results
│
├── docs/
│   ├── methodology.md          # Methodology summary
│   └── data_dictionary.md      # Variables, units, and operational meaning
│
├── README.md                   # Project overview and workflow
├── requirements.txt            # Python dependencies
└── .gitignore                  # Ignored files
```

## Technologies Used
- **Python 3.11** – Main programming language for data processing, modeling, and evaluation
- **Jupyter Notebook 7.0+** – Interactive workflow for EDA, feature selection, and model development
- **NumPy 1.26+** – Numerical computing and array operations
- **Pandas 2.1+** – Data cleaning, transformation, and tabular analysis
- **Matplotlib 3.8+** – Data visualization and performance plots
- **Seaborn 0.13+** – Statistical graphics for exploratory analysis
- **Scikit-learn 1.4+** – Regression models, preprocessing, feature selection, and validation
- **XGBoost 2.0+** – Extreme Gradient Boosting model for non-linear ECD prediction
- **TensorFlow 2.15+ / Keras 2.15+** – Artificial Neural Network development and training
- **SciPy 1.11+** – Statistical and scientific computing support
- **Joblib 1.3+** – Model serialization and reusable pipeline storage
- **Git 2.40+** – Version control and project tracking
- **GitHub** – Code repository, collaboration, and documentation hosting

## Methodology

1. **Data collection:** Gathering drilling, geological, and ECD records from horizontal wells.
2. **Data cleaning:** Restoring files, converting to CSV, removing invalid records, and treating outliers.
3. **EDA:** Exploring distributions, trends, and relationships between variables.
4. **Feature engineering:** Selecting, scaling, and transforming the most relevant predictors.
5. **Modeling:** Training regression, ensemble, and ANN models for ECD prediction.
6. **Validation:** Comparing models with cross-validation and testing on unseen wells.

## Conclusions

Among all the evaluated models, XGBoost stood out as the best predictor of Equivalent Circulating Density (ECD), achieving strong performance metrics on the test dataset (MSE = 0.014, R² = 0.866) and maintaining its accuracy even under external validation scenarios using data not included during the training phase. This behavior reinforces its practical applicability in real drilling operations, where accurate ECD estimation is critical to prevent operational problems while also contributing to relevant cost optimization.

During the data preparation phase, more than 101,000 records from 16 wells were processed, from which 5,416 records with sufficient data quality were selected for modeling. Descriptive analysis and the exploration of relationships between variables revealed high collinearity and non-linear behavior among predictors. This justified the use of techniques such as Variance Inflation Factor (VIF) to reduce the initial set of variables to those with genuine explanatory power, thereby strengthening the stability and robustness of the model.

The comparative analysis with previous studies (Alsaihati et al., Roy et al., and Alkinani et al.) demonstrated that the selected models are consistent with the approaches reported in the literature given the available variables, and that the methodology applied in this study is valid for real drilling conditions in horizontal well sections. Unlike those studies, this research incorporated derived variables such as Progress, which resulted in improved predictive performance.

Finally, although Artificial Neural Network (ANN) models demonstrated acceptable learning capability during the training phase, they exhibited overfitting issues when generalizing, particularly when evaluated with unseen data. This finding suggests that in scenarios with limited data volume, the complexity of neural networks may become a limitation unless accompanied by appropriate regularization techniques and a larger dataset.

## Recommendations

Future work should expand the dataset by including a larger and more diverse set of wells, with more complex directional trajectories, varied geological formations, and different operational conditions such as mud properties, depth, and pressure. This would improve dataset representativeness, reduce model bias, and strengthen generalization to new drilling scenarios, fields, and regions.

It is also recommended to develop a real-time deployment system integrated with WITSML or on-site mud logging acquisition platforms, allowing the trained model to support live operations through automated ECD alerts, real-time drilling parameter optimization, and reduced risks such as lost circulation or formation fracture.

## Contact
**Andrés Felipe Ayala**
- LinkedIn: [andresfayalac](www.linkedin.com/in/andresfayalac)
- Email: andresfayalac@gmail.com
- Portfolio: [andresfayalac/notion](https://www.notion.so/Portafolio-Tech-Spa-3215d87f050480feaff0c04a465d6395?source=copy_link)

## References
- Gamal, H., Abdelaal, A., & Elkatatny, S. (2021). Machine learning models for equivalent circulating density prediction from drilling data. ACS omega, 6(4), 27430-27442.
- Ward, C., & Andreassen, E. (1998). Pressure-while-drilling data improves reservoir drilling performance. SPE drilling & completion 13, 19-24.
- Alsaihati, A., Elkatatny, S., & Abdulraheem, A. (2021). Real-time prediction of equivalent circulation density for horizontal wells using intelligent machines. ACS omega, 6, 934-942.
- Roy, V., Pandey, A., Saxena, A., & Sharma, S. (2022). Assessment of Machine Learning Techniques for Real-Time Prediction of Equivalent Circulating Density. In Offshore Technology Conference Asia. OnePetro. 
- Alkinani, H. H., Al-Hameedi, A., Dunn-Norman, S., & Lian, D. (2019). Application of artificial neural networks in the drilling processes: Can equivalent circulation density be estimated prior to drilling? Egyptian - Journal of Petroleum, 29, 121-126.
- Ward, C., & Andreassen, E. (1998). Pressure-While-Drilling data improve reservoir drilling performance (SPE 37588). Society of Petroleum Engineers. https://doi.org/10.2118/37588-MS.
- Doraiswamy, D. (s.f.). The origin of rheology: A short historical excursion. DuPont iTechnologies, Experimental Station.
- Gamal, H., Abdeaal, A., & Elkatatny, S. (2021). Intelligent prediction of the equivalent circulating density from surface data sensors during drilling by employing machine learning techniques [Preprint]. Research Square.
- Kandil, A., Khaled, S., & Elfakharany, T. (2023). Prediction of the equivalent circulation density using machine learning algorithms based on real-time data. AIMS Energy, 11(3), 425–453. https://doi.org/10.3934/energy.2023023.
- Saihati, A., Elkatatny, S., Mahmoud, A. A., & Abdulraheem, A. (2021). Use of machine learning and data analytics to detect downhole abnormalities while drilling horizontal wells, with real case study. Journal of Energy Resources Technology, Transactions of the ASME, 143(4), 043201. https://doi.org/10.1115/1.4048070.
- Gamal, H., Abdeaal, A., Alsaihati, A., Elkatatny, S., & Abdulraheem, A. (2021, June). Artificial neural network model for predicting the equivalent circulating density from drilling parameters (ARMA 21–1916). 55th US Rock Mechanics/Geomechanics Symposium, Houston, TX. American Rock Mechanics Association.
- Abdeaal, A., Elkatatny, S., Gamal, H., & Ziadat, W. (2023, June). Drilling data based approach for equivalent circulation density prediction while drilling (ARMA 23–0722). 57th US Rock Mechanics/Geomechanics Symposium, Atlanta, GA. American Rock Mechanics Association.
