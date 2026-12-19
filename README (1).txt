LUNG CANCER KNN STREAMLIT APP

FILES
- app.py: Streamlit web application
- train_knn.py: KNN training script
- requirements.txt: required packages
- survey lung cancer.csv: your dataset (download/use the same dataset referenced in your notebook)

OPTION A - RUN APP AND TRAIN INSIDE STREAMLIT
1. Put app.py, train_knn.py and requirements.txt in one folder.
2. Open terminal in that folder.
3. Run: pip install -r requirements.txt
4. Run: streamlit run app.py
5. Open the local URL shown in terminal.
6. Upload survey lung cancer.csv and click Train KNN model.
7. Enter survey details and click Predict.

OPTION B - TRAIN FROM TERMINAL FIRST
1. Put survey lung cancer.csv in the same folder.
2. Run: python train_knn.py --data "survey lung cancer.csv"
3. This creates lung_cancer_knn.pkl.
4. Run: streamlit run app.py

IMPORTANT
- CSV must contain the survey features and LUNG_CANCER target column.
- The app accepts the common trailing-space variants in CSV column names.
- Survey encoding: 1 = No and 2 = Yes (text Yes/No is also accepted).
- This is an educational demonstration, not a medical diagnostic tool.
