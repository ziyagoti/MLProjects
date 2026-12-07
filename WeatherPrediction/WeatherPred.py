import streamlit as st
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report

import joblib

# Page Configuration

st.set_page_config(page_title="Weather Classification",page_icon="🌦️",layout="wide")

# Sidebar Design

st.sidebar.title("🌦️ Weather AI")

st.sidebar.write("Weather Classification System")

st.sidebar.divider()

st.sidebar.subheader("Project Information")
st.sidebar.info("This project predicts weather conditions "
                "using Machine Learning Classification Models.")

st.sidebar.subheader("Machine Learning Models")
st.sidebar.write("1. Logistic Regression")
st.sidebar.write("2. Random Forest")
st.sidebar.write("3. KNN")
st.sidebar.write("4. Decision Tree")
st.sidebar.write("5. Naive Bayes")
st.sidebar.divider()
st.sidebar.caption("Developed using Python & Streamlit")

# Sidebar Navigation

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "📊 Data Analysis",
        "⚙️ Data Preprocessing",
        "🤖 Model Performance",
        "🌦️ Weather Prediction"
    ]
)
# Load Dataset
df = pd.read_csv("weather_classification_data.csv")
# Home Page

if page == "🏠 Home":
    # Main Page Design

    st.title("🌦️ Weather Classification System")

    st.markdown("### Welcome to Weather AI")

    st.write(
        "This Machine Learning application predicts weather "
        "conditions using different classification algorithms."
    )

    st.divider()
    # Project Overview Cards

    st.subheader("📊 Project Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Dataset", "Weather Data")

    with col2:
        st.metric("ML Models", "5")

    with col3:
        st.metric("Prediction", "Weather Classification")

    # Weather Classes

    st.divider()

    st.subheader("🌤️ Weather Conditions")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.info("☀️ Sunny")

    with col2:
        st.info("🌧️ Rainy")

    with col3:
        st.info("☁️ Cloudy")

    with col4:
        st.info("❄️ Snowy")


# Data Analysis Page

if page == "📊 Data Analysis":

    st.title("📊 Data Analysis")

    tab1, tab2, tab3, tab4 = st.tabs([
        "📋 Dataset Overview",
        "🧹 Data Cleaning",
        "📊 Data Visualization",
        "🔗 Correlation Analysis"
    ])

    # Dataset Overview Tab

    with tab1:

        st.subheader("📋 Dataset Overview")
        st.subheader("Dataset")

        st.write(df)
        st.write("First 5 Rows")
        st.dataframe(df.head(), use_container_width=True)

        st.write("Dataset Shape")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Total Rows", df.shape[0])

        with col2:
            st.metric("Total Columns", df.shape[1])

        st.write("Dataset Information")
        st.dataframe(df.dtypes.astype(str), use_container_width=True)

        st.write("Dataset Columns")
        st.write(df.columns.tolist())

        st.write("Statistical Summary")
        st.dataframe(df.describe(), use_container_width=True)

    # Data Cleaning Tab

    with tab2:

        st.subheader("🧹 Data Cleaning Report")

        # Missing Values

        missing_values = df.isnull().sum()

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Total Missing Values", missing_values.sum())

        with col2:
            st.metric("Total Duplicate Rows", df.duplicated().sum())

        st.divider()

        st.write("Missing Values in Each Column")
        st.dataframe(missing_values, use_container_width=True)

        st.write("Duplicate Rows")
        st.write(df.duplicated().sum())


# Weather Type Distribution

    # Data Visualization Tab

    with tab3:

        st.subheader("🌦️ Weather Category Distribution")

        fig, ax = plt.subplots(figsize=(8, 5))

        sns.countplot(
            data=df,
            x="target",
            hue="target",
            palette="Set2",
            legend=False,
            ax=ax
        )

        ax.set_title("Weather Category Distribution")
        ax.set_xlabel("Weather Type")
        ax.set_ylabel("Count")

        st.pyplot(fig)
        plt.close(fig)

        # Numerical Data Distribution

        st.subheader("📊 Numerical Data Distribution")

        numeric_columns = df.select_dtypes(include="number").columns

        # Histogram

        st.write("Distribution of Numerical Features")

        for column in numeric_columns:

            if column == "id":
                continue

            fig, ax = plt.subplots(figsize=(8, 4))

            sns.histplot(data=df, x=column, kde=True, ax=ax)

            ax.set_title(f"Distribution of {column}")
            ax.set_xlabel(column)
            ax.set_ylabel("Frequency")

            st.pyplot(fig)
            plt.close(fig)

        # Boxplot

        st.subheader("📦 Outlier Detection Using Boxplot")

        for column in numeric_columns:

            if column == "id":
                continue

            fig, ax = plt.subplots(figsize=(8, 4))

            sns.boxplot(data=df, x=column, ax=ax)

            ax.set_title(f"Boxplot of {column}")
            ax.set_xlabel(column)

            st.pyplot(fig)
            plt.close(fig)

        # Categorical Data

        st.subheader("Categorical Data Distribution")

        categorical_columns = df.select_dtypes(include="object").columns

        for column in categorical_columns:

            if column == "target":
                continue

            fig, ax = plt.subplots(figsize=(8, 4))

            sns.countplot(
                data=df,
                x=column,
                hue=column,
                palette="Set2",
                legend=False,
                ax=ax
            )

            ax.set_title(f"Distribution of {column}")
            ax.set_xlabel(column)
            ax.set_ylabel("Count")
            ax.tick_params(axis="x", rotation=30)

            st.pyplot(fig)
            plt.close(fig)

        # Outlier Count

        st.subheader("Outlier Count")

        for column in numeric_columns:

            if column == "id":
                continue

            Q1 = df[column].quantile(0.25)
            Q3 = df[column].quantile(0.75)

            IQR = Q3 - Q1

            lower_limit = Q1 - 1.5 * IQR
            upper_limit = Q3 + 1.5 * IQR

            outliers = df[
                (df[column] < lower_limit) |
                (df[column] > upper_limit)
            ]

            st.write(column, ":", len(outliers))

        # Outlier Value Analysis

        st.subheader("Outlier Value Analysis")

        for column in numeric_columns:

            if column == "id":
                continue

            Q1 = df[column].quantile(0.25)
            Q3 = df[column].quantile(0.75)

            IQR = Q3 - Q1

            lower_limit = Q1 - 1.5 * IQR
            upper_limit = Q3 + 1.5 * IQR

            outliers = df[
                (df[column] < lower_limit) |
                (df[column] > upper_limit)
            ]

            if len(outliers) > 0:

                st.write(f"**{column}**")
                st.write("Minimum Outlier:", outliers[column].min())
                st.write("Maximum Outlier:", outliers[column].max())

    # Correlation Analysis Tab

    with tab4:

        st.subheader("🔗 Correlation Heatmap")

        numeric_columns = df.select_dtypes(include="number").columns

        corr = df[numeric_columns].corr()

        fig, ax = plt.subplots(figsize=(10, 6))

        sns.heatmap(
            corr,
            annot=True,
            cmap="coolwarm",
            fmt=".2f",
            ax=ax
        )

        ax.set_title("Correlation Heatmap")

        st.pyplot(fig)
        plt.close(fig)


# Remove Unnecessary ID Column

df = df.drop("id", axis=1)

# Separate Input and Target

X = df.drop("target", axis=1)
Y = df["target"]

# One Hot Encoding
X = pd.get_dummies(X,columns=["Cloud Cover", "Season", "Location"],dtype=int)

# Label Encoding
le = LabelEncoder()
Y = le.fit_transform(Y)

# Train Test Split

X_train, X_test, Y_train, Y_test = train_test_split(X,Y,test_size=0.2,random_state=42,stratify=Y)

# Feature Scaling

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# Preprocessing Dashboard

if page == "⚙️ Data Preprocessing":

    st.title("⚙️ Data Preprocessing")
    st.write("Dataset preparation before Machine Learning model training.")

    st.divider()

    # Preprocessing Overview

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Features", X.shape[1])

    with col2:
        st.metric("Training Records", X_train.shape[0])

    with col3:
        st.metric("Testing Records", X_test.shape[0])

    st.divider()

    # Preprocessing Steps

    tab1, tab2, tab3, tab4 = st.tabs([
        "📌 X & Y Separation",
        "🔄 Encoding",
        "✂️ Train Test Split",
        "📏 Feature Scaling"
    ])

    # X and Y Separation

    with tab1:

        st.subheader("Independent Variables (X)")

        st.dataframe(X.head(), use_container_width=True)

        st.write("X Shape:", X.shape)

        st.divider()

        st.subheader("Target Variable (Y)")

        st.dataframe(
            pd.DataFrame(Y, columns=["Encoded Target"]).head(),
            use_container_width=True
        )

        st.write("Y Shape:", Y.shape)

    # Encoding

    with tab2:

        st.subheader("One Hot Encoding")

        st.write("Categorical columns converted into numerical columns.")

        st.dataframe(X.head(), use_container_width=True)

        st.divider()

        st.subheader("Label Encoding")

        encoding_data = pd.DataFrame({
            "Weather Category": le.classes_,
            "Encoded Value": range(len(le.classes_))
        })

        st.dataframe(encoding_data, use_container_width=True)

    # Train Test Split

    with tab3:

        st.subheader("Training and Testing Data")

        col1, col2 = st.columns(2)

        with col1:
            st.success("Training Data")
            st.metric("Training Rows", X_train.shape[0])
            st.write("Features:", X_train.shape[1])

        with col2:
            st.info("Testing Data")
            st.metric("Testing Rows", X_test.shape[0])
            st.write("Features:", X_test.shape[1])

        st.divider()

        st.write("Training Data Preview")
        st.dataframe(X_train.head(), use_container_width=True)

        st.write("Testing Data Preview")
        st.dataframe(X_test.head(), use_container_width=True)

    # Feature Scaling

    with tab4:

        st.subheader("Standard Scaler")

        col1, col2 = st.columns(2)

        with col1:

            st.success("Scaled Training Data")

            st.dataframe(
                pd.DataFrame(
                    X_train_scaled,
                    columns=X_train.columns
                ).head(),
                use_container_width=True
            )

        with col2:

            st.info("Scaled Testing Data")

            st.dataframe(
                pd.DataFrame(
                    X_test_scaled,
                    columns=X_test.columns
                ).head(),
                use_container_width=True
            )
# Logistic Regression Model

lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_scaled, Y_train)

Y_pred_lr = lr_model.predict(X_test_scaled)

# Random Forest Classifier
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, Y_train)

Y_pred_rf = rf_model.predict(X_test)

# KNN Classifier
knn_model = KNeighborsClassifier()
knn_model.fit(X_train_scaled, Y_train)

Y_pred_knn = knn_model.predict(X_test_scaled)

# Decision Tree Classifier

dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, Y_train)

Y_pred_dt = dt_model.predict(X_test)

# Gaussian Naive Bayes

nb_model = GaussianNB()
nb_model.fit(X_train, Y_train)

Y_pred_nb = nb_model.predict(X_test)

# Model Performance Page

if page == "🤖 Model Performance":

    st.title("🤖 Model Performance Dashboard")
    st.write("Comparison of Five Machine Learning Classification Models.")
    st.divider()

    # Model Accuracy

    st.subheader("📊 Model Accuracy")

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric("Logistic Regression", f"{accuracy_score(Y_test, Y_pred_lr) * 100:.2f}%")

    with col2:
        st.metric("Random Forest", f"{accuracy_score(Y_test, Y_pred_rf) * 100:.2f}%")

    with col3:
        st.metric("KNN", f"{accuracy_score(Y_test, Y_pred_knn) * 100:.2f}%")

    with col4:
        st.metric("Decision Tree", f"{accuracy_score(Y_test, Y_pred_dt) * 100:.2f}%")

    with col5:
        st.metric("Naive Bayes", f"{accuracy_score(Y_test, Y_pred_nb) * 100:.2f}%")

    st.divider()

    # Model Precision

    st.subheader("🎯 Model Precision")

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric("Logistic Regression", f"{precision_score(Y_test, Y_pred_lr, average='weighted') * 100:.2f}%")

    with col2:
        st.metric("Random Forest", f"{precision_score(Y_test, Y_pred_rf, average='weighted') * 100:.2f}%")

    with col3:
        st.metric("KNN", f"{precision_score(Y_test, Y_pred_knn, average='weighted') * 100:.2f}%")

    with col4:
        st.metric("Decision Tree", f"{precision_score(Y_test, Y_pred_dt, average='weighted') * 100:.2f}%")

    with col5:
        st.metric("Naive Bayes", f"{precision_score(Y_test, Y_pred_nb, average='weighted') * 100:.2f}%")

    st.divider()

    # Model Recall

    st.subheader("📈 Model Recall")

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric("Logistic Regression", f"{recall_score(Y_test, Y_pred_lr, average='weighted') * 100:.2f}%")

    with col2:
        st.metric("Random Forest", f"{recall_score(Y_test, Y_pred_rf, average='weighted') * 100:.2f}%")

    with col3:
        st.metric("KNN", f"{recall_score(Y_test, Y_pred_knn, average='weighted') * 100:.2f}%")

    with col4:
        st.metric("Decision Tree", f"{recall_score(Y_test, Y_pred_dt, average='weighted') * 100:.2f}%")

    with col5:
        st.metric("Naive Bayes", f"{recall_score(Y_test, Y_pred_nb, average='weighted') * 100:.2f}%")

    st.divider()

    # Model F1 Score

    st.subheader("📌 Model F1 Score")

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric("Logistic Regression", f"{f1_score(Y_test, Y_pred_lr, average='weighted') * 100:.2f}%")

    with col2:
        st.metric("Random Forest", f"{f1_score(Y_test, Y_pred_rf, average='weighted') * 100:.2f}%")

    with col3:
        st.metric("KNN", f"{f1_score(Y_test, Y_pred_knn, average='weighted') * 100:.2f}%")

    with col4:
        st.metric("Decision Tree", f"{f1_score(Y_test, Y_pred_dt, average='weighted') * 100:.2f}%")

    with col5:
        st.metric("Naive Bayes", f"{f1_score(Y_test, Y_pred_nb, average='weighted') * 100:.2f}%")

    st.divider()

    # Model Comparison Table

    st.subheader("📋 Model Comparison Table")

    results = pd.DataFrame({
        "Model": [
            "Logistic Regression",
            "Random Forest",
            "KNN",
            "Decision Tree",
            "Naive Bayes"
        ],
        "Accuracy": [
            accuracy_score(Y_test, Y_pred_lr),
            accuracy_score(Y_test, Y_pred_rf),
            accuracy_score(Y_test, Y_pred_knn),
            accuracy_score(Y_test, Y_pred_dt),
            accuracy_score(Y_test, Y_pred_nb)
        ],
        "Precision": [
            precision_score(Y_test, Y_pred_lr, average="weighted"),
            precision_score(Y_test, Y_pred_rf, average="weighted"),
            precision_score(Y_test, Y_pred_knn, average="weighted"),
            precision_score(Y_test, Y_pred_dt, average="weighted"),
            precision_score(Y_test, Y_pred_nb, average="weighted")
        ],
        "Recall": [
            recall_score(Y_test, Y_pred_lr, average="weighted"),
            recall_score(Y_test, Y_pred_rf, average="weighted"),
            recall_score(Y_test, Y_pred_knn, average="weighted"),
            recall_score(Y_test, Y_pred_dt, average="weighted"),
            recall_score(Y_test, Y_pred_nb, average="weighted")
        ],
        "F1 Score": [
            f1_score(Y_test, Y_pred_lr, average="weighted"),
            f1_score(Y_test, Y_pred_rf, average="weighted"),
            f1_score(Y_test, Y_pred_knn, average="weighted"),
            f1_score(Y_test, Y_pred_dt, average="weighted"),
            f1_score(Y_test, Y_pred_nb, average="weighted")
        ]
    })

    st.dataframe(
        results.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # Tabs

    tab1, tab2 = st.tabs([
        "📈 Model Comparison Graph",
        "🎯 Confusion Matrix"
    ])

    with tab1:

        st.subheader("Model Comparison Graph")

        results_plot = results.set_index("Model")
        st.bar_chart(results_plot)

    with tab2:

        st.subheader("Random Forest - Confusion Matrix")

        cm = confusion_matrix(Y_test, Y_pred_rf)

        fig, ax = plt.subplots(figsize=(8, 5))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=le.classes_,
            yticklabels=le.classes_,
            ax=ax
        )

        ax.set_xlabel("Predicted Weather")
        ax.set_ylabel("Actual Weather")
        ax.set_title("Random Forest Confusion Matrix")

        st.pyplot(fig)
        plt.close(fig)

    st.divider()

    # Classification Report

    st.subheader("📄 Random Forest - Classification Report")

    report = classification_report(
        Y_test,
        Y_pred_rf,
        target_names=le.classes_
    )

    st.text(report)

    st.divider()

    # Best Model Selection

    st.subheader("Best Model Selection")

    best_model = rf_model

    st.success("Best Model: Random Forest")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Accuracy", f"{accuracy_score(Y_test, Y_pred_rf) * 100:.2f}%")

    with col2:
        st.metric("Precision", f"{precision_score(Y_test, Y_pred_rf, average='weighted') * 100:.2f}%")

    with col3:
        st.metric("Recall", f"{recall_score(Y_test, Y_pred_rf, average='weighted') * 100:.2f}%")

    with col4:
        st.metric("F1 Score", f"{f1_score(Y_test, Y_pred_rf, average='weighted') * 100:.2f}%")

    st.divider()

    # Save Best Model

    st.subheader("Save Best Model")

    joblib.dump(best_model, "C:\\TOPS\\Projects\\WeatherPrediciton\\weather_model.pkl")
    joblib.dump(scaler, "C:\\TOPS\\Projects\\WeatherPrediciton\\weather_scaler.pkl")

    st.success("Model and Scaler Saved Successfully!")


# Weather Prediction Page

if page == "🌦️ Weather Prediction":

    st.title("🌦️ Weather Prediction")
    st.write("Select Weather Details to Predict the Weather")

    st.header("Weather Conditions")

    # User Inputs

    temperature = st.number_input(
        "Temperature",
        min_value=-50.0,
        max_value=60.0,
        value=25.0
    )

    humidity = st.number_input(
        "Humidity",
        min_value=0.0,
        max_value=100.0,
        value=50.0
    )

    wind_speed = st.number_input(
        "Wind Speed",
        min_value=0.0,
        max_value=200.0,
        value=10.0
    )

    precipitation = st.number_input(
        "Precipitation (%)",
        min_value=0.0,
        max_value=100.0,
        value=10.0
    )

    cloud_cover = st.selectbox(
        "Cloud Cover",
        sorted(df["Cloud Cover"].unique())
    )

    pressure = st.number_input(
        "Atmospheric Pressure",
        min_value=800.0,
        max_value=1200.0,
        value=1013.0
    )

    uv_index = st.number_input(
        "UV Index",
        min_value=0.0,
        max_value=20.0,
        value=5.0
    )

    season = st.selectbox(
        "Season",
        sorted(df["Season"].unique())
    )

    visibility = st.number_input(
        "Visibility",
        min_value=0.0,
        max_value=30.0,
        value=10.0
    )

    location = st.selectbox(
        "Location",
        sorted(df["Location"].unique())
    )

    # Prediction Button

    if st.button("Predict Weather"):

        # Create Input Data

        input_data = pd.DataFrame([{
            "Temperature": temperature,
            "Humidity": humidity,
            "Wind Speed": wind_speed,
            "Precipitation (%)": precipitation,
            "Cloud Cover": cloud_cover,
            "Atmospheric Pressure": pressure,
            "UV Index": uv_index,
            "Season": season,
            "Visibility": visibility,
            "Location": location
        }])

        # One Hot Encoding

        input_encoded = pd.get_dummies(
            input_data,
            columns=["Cloud Cover", "Season", "Location"],
            dtype=int
        )

        # Match Training Columns

        input_encoded = input_encoded.reindex(
            columns=X.columns,
            fill_value=0
        )

        # Predict Weather

        prediction = rf_model.predict(input_encoded)

        # Decode Prediction

        predicted_weather = le.inverse_transform(prediction)[0]

        # Display Result

        st.success(f"Predicted Weather: {predicted_weather}")

        st.balloons()



# # Logistic Regression Model
#
# lr_model = LogisticRegression(max_iter=1000)
# lr_model.fit(X_train_scaled, Y_train)
#
# Y_pred_lr = lr_model.predict(X_test_scaled)
#
# # Random Forest Classifier
# rf_model = RandomForestClassifier(random_state=42)
# rf_model.fit(X_train, Y_train)
#
# Y_pred_rf = rf_model.predict(X_test)
#
# # KNN Classifier
# knn_model = KNeighborsClassifier()
# knn_model.fit(X_train_scaled, Y_train)
#
# Y_pred_knn = knn_model.predict(X_test_scaled)
#
# # Decision Tree Classifier
#
# dt_model = DecisionTreeClassifier(random_state=42)
# dt_model.fit(X_train, Y_train)
#
# Y_pred_dt = dt_model.predict(X_test)
#
# # Gaussian Naive Bayes
#
# nb_model = GaussianNB()
# nb_model.fit(X_train, Y_train)
#
# Y_pred_nb = nb_model.predict(X_test)
#
# # Model Accuracy
#
# st.subheader("Model Accuracy")
# st.write("Logistic Regression:", accuracy_score(Y_test, Y_pred_lr))
# st.write("Random Forest:", accuracy_score(Y_test, Y_pred_rf))
# st.write("KNN:", accuracy_score(Y_test, Y_pred_knn))
# st.write("Decision Tree:", accuracy_score(Y_test, Y_pred_dt))
# st.write("Naive Bayes:", accuracy_score(Y_test, Y_pred_nb))
#
# st.subheader("Model Precision")
#
# st.write("Logistic Regression:", precision_score(Y_test, Y_pred_lr, average="weighted"))
# st.write("Random Forest:", precision_score(Y_test, Y_pred_rf, average="weighted"))
# st.write("KNN:", precision_score(Y_test, Y_pred_knn, average="weighted"))
# st.write("Decision Tree:", precision_score(Y_test, Y_pred_dt, average="weighted"))
# st.write("Naive Bayes:", precision_score(Y_test, Y_pred_nb, average="weighted"))
#
# st.subheader("Model Recall")
#
# st.write("Logistic Regression:", recall_score(Y_test, Y_pred_lr, average="weighted"))
# st.write("Random Forest:", recall_score(Y_test, Y_pred_rf, average="weighted"))
# st.write("KNN:", recall_score(Y_test, Y_pred_knn, average="weighted"))
# st.write("Decision Tree:", recall_score(Y_test, Y_pred_dt, average="weighted"))
# st.write("Naive Bayes:", recall_score(Y_test, Y_pred_nb, average="weighted"))
#
# st.subheader("Model F1 Score")
#
# st.write("Logistic Regression:", f1_score(Y_test, Y_pred_lr, average="weighted"))
# st.write("Random Forest:", f1_score(Y_test, Y_pred_rf, average="weighted"))
# st.write("KNN:", f1_score(Y_test, Y_pred_knn, average="weighted"))
# st.write("Decision Tree:", f1_score(Y_test, Y_pred_dt, average="weighted"))
# st.write("Naive Bayes:", f1_score(Y_test, Y_pred_nb, average="weighted"))
#
# st.subheader("Model Comparison Table")
#
# results = pd.DataFrame({
# "Model": [
#         "Logistic Regression",
#         "Random Forest",
#         "KNN",
#         "Decision Tree",
#         "Naive Bayes"
#     ],
# "Accuracy": [
#         accuracy_score(Y_test, Y_pred_lr),
#         accuracy_score(Y_test, Y_pred_rf),
#         accuracy_score(Y_test, Y_pred_knn),
#         accuracy_score(Y_test, Y_pred_dt),
#         accuracy_score(Y_test, Y_pred_nb)
#     ],
# "Precision": [
#         precision_score(Y_test, Y_pred_lr, average="weighted"),
#         precision_score(Y_test, Y_pred_rf, average="weighted"),
#         precision_score(Y_test, Y_pred_knn, average="weighted"),
#         precision_score(Y_test, Y_pred_dt, average="weighted"),
#         precision_score(Y_test, Y_pred_nb, average="weighted")
#     ],
# "Recall": [
#         recall_score(Y_test, Y_pred_lr, average="weighted"),
#         recall_score(Y_test, Y_pred_rf, average="weighted"),
#         recall_score(Y_test, Y_pred_knn, average="weighted"),
#         recall_score(Y_test, Y_pred_dt, average="weighted"),
#         recall_score(Y_test, Y_pred_nb, average="weighted")
#     ],
# "F1 Score": [
#         f1_score(Y_test, Y_pred_lr, average="weighted"),
#         f1_score(Y_test, Y_pred_rf, average="weighted"),
#         f1_score(Y_test, Y_pred_knn, average="weighted"),
#         f1_score(Y_test, Y_pred_dt, average="weighted"),
#         f1_score(Y_test, Y_pred_nb, average="weighted")
#     ]
# })
#
# st.dataframe(results.round(4), use_container_width=True)
#
# st.subheader("Model Comparison Graph")
# results_plot = results.set_index("Model")
# st.bar_chart(results_plot)
#
# st.subheader("Random Forest - Confusion Matrix")
# cm = confusion_matrix(Y_test, Y_pred_rf)
# fig, ax = plt.subplots()
# sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
# st.pyplot(fig)
#
# st.subheader("Random Forest - Classification Report")
# report = classification_report(Y_test,Y_pred_rf,target_names=le.classes_)
# st.text(report)
#
# st.subheader("Best Model Selection")
#
# best_model = rf_model
#
# st.success("Best Model: Random Forest")
# st.write("Accuracy:", accuracy_score(Y_test, Y_pred_rf))
# st.write("Precision:", precision_score(Y_test, Y_pred_rf, average="weighted"))
# st.write("Recall:", recall_score(Y_test, Y_pred_rf, average="weighted"))
# st.write("F1 Score:", f1_score(Y_test, Y_pred_rf, average="weighted"))
#
# st.subheader("Save Best Model")
#
# joblib.dump(best_model, "weather_model.pkl")
# joblib.dump(scaler, "weather_scaler.pkl")
# st.success("Model and Scaler Saved Successfully!")