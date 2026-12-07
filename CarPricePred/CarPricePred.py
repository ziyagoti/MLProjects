
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


# Page Design

st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Car Price Prediction")
st.write("Predict the selling price of a used car using Machine Learning.")

st.sidebar.title("⚙️ Project Options")

show_data = st.sidebar.checkbox("Show Dataset", value=True)
show_summary = st.sidebar.checkbox("Show Data Summary")
show_analysis = st.sidebar.checkbox("Show Data Analysis")
show_models = st.sidebar.checkbox("Show Model Performance", value=True)
show_prediction = st.sidebar.checkbox("Show Car Price Prediction", value=True)


# Upload Dataset

uploaded_file = st.file_uploader("Upload Car Dataset (CSV)", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    try:
        df = pd.read_csv("Car details v3.csv")
    except FileNotFoundError:
        st.warning("Please upload your Car details v3.csv file.")
        st.stop()


# Clean Column Names

df.columns = df.columns.str.strip().str.lower()

# Rename Mileage Column

for column in df.columns:
    if column.startswith("mileage"):
        df = df.rename(columns={column: "mileage"})


# Remove Unnecessary Columns

df = df.drop(columns=["name", "torque"], errors="ignore")


# Convert Numeric Columns

numeric_columns = [
    "year",
    "km_driven",
    "selling_price",
    "mileage",
    "engine",
    "max_power",
    "seats"
]

for column in numeric_columns:
    if column in df.columns:
        df[column] = pd.to_numeric(
            df[column].astype(str).str.extract(r"(\d+\.?\d*)")[0],
            errors="coerce"
        )


# Remove Rows Without Target

df = df.dropna(subset=["selling_price"])

# Fill Missing Values

for column in numeric_columns:
    if column in df.columns and column != "selling_price":
        df[column] = df[column].fillna(df[column].median())

categorical_columns = [
    "fuel",
    "seller_type",
    "transmission",
    "owner"
]

for column in categorical_columns:
    if column in df.columns:
        df[column] = df[column].fillna(df[column].mode()[0])


# Separate Input and Target

X = df.drop("selling_price", axis=1)
Y = df["selling_price"]

# One Hot Encoding

X = pd.get_dummies(X, dtype=int)

# Train Test Split

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)

# Feature Scaling

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# Linear Regression Model

lr_model = LinearRegression()

lr_model.fit(X_train_scaled, Y_train)

Y_pred_lr = lr_model.predict(X_test_scaled)


# Decision Tree Regressor

dt_model = DecisionTreeRegressor(random_state=42)

dt_model.fit(X_train, Y_train)

Y_pred_dt = dt_model.predict(X_test)


# Random Forest Regressor

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, Y_train)

Y_pred_rf = rf_model.predict(X_test)


# KNN Regressor

knn_model = KNeighborsRegressor(n_neighbors=5)

knn_model.fit(X_train_scaled, Y_train)

Y_pred_knn = knn_model.predict(X_test_scaled)


# Model Performance

lr_r2 = r2_score(Y_test, Y_pred_lr)
dt_r2 = r2_score(Y_test, Y_pred_dt)
rf_r2 = r2_score(Y_test, Y_pred_rf)
knn_r2 = r2_score(Y_test, Y_pred_knn)

lr_mae = mean_absolute_error(Y_test, Y_pred_lr)
dt_mae = mean_absolute_error(Y_test, Y_pred_dt)
rf_mae = mean_absolute_error(Y_test, Y_pred_rf)
knn_mae = mean_absolute_error(Y_test, Y_pred_knn)

lr_mse = mean_squared_error(Y_test, Y_pred_lr)
dt_mse = mean_squared_error(Y_test, Y_pred_dt)
rf_mse = mean_squared_error(Y_test, Y_pred_rf)
knn_mse = mean_squared_error(Y_test, Y_pred_knn)

lr_rmse = np.sqrt(lr_mse)
dt_rmse = np.sqrt(dt_mse)
rf_rmse = np.sqrt(rf_mse)
knn_rmse = np.sqrt(knn_mse)


# Model Comparison

results = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Decision Tree",
        "Random Forest",
        "KNN"
    ],
    "R2 Score": [
        lr_r2,
        dt_r2,
        rf_r2,
        knn_r2
    ],
    "MAE": [
        lr_mae,
        dt_mae,
        rf_mae,
        knn_mae
    ],
    "MSE": [
        lr_mse,
        dt_mse,
        rf_mse,
        knn_mse
    ],
    "RMSE": [
        lr_rmse,
        dt_rmse,
        rf_rmse,
        knn_rmse
    ]
})

# Select Best Model

best_model_name = results.loc[
    results["R2 Score"].idxmax(), "Model"
]

if best_model_name == "Linear Regression":
    best_model = lr_model
elif best_model_name == "Decision Tree":
    best_model = dt_model
elif best_model_name == "Random Forest":
    best_model = rf_model
else:
    best_model = knn_model


# Dataset Section

if show_data:
    st.header("📁 Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.write("Total Rows:", df.shape[0])
    st.write("Total Columns:", df.shape[1])


# Summary Section

if show_summary:
    st.header("📊 Data Summary")

    st.write(df.describe())

    st.subheader("Missing Values")
    st.write(df.isnull().sum())


# Data Analysis Section

if show_analysis:
    st.header("📈 Data Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Selling Price Distribution")

        fig, ax = plt.subplots()
        sns.histplot(df["selling_price"], kde=True, ax=ax)
        ax.set_xlabel("Selling Price")
        st.pyplot(fig)

    with col2:
        st.subheader("Year vs Selling Price")

        fig, ax = plt.subplots()
        sns.scatterplot(
            data=df,
            x="year",
            y="selling_price",
            ax=ax
        )
        st.pyplot(fig)

    st.subheader("Correlation Heatmap")

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(
        df.select_dtypes(include="number").corr(),
        annot=True,
        cmap="coolwarm",
        ax=ax
    )
    st.pyplot(fig)


# Model Performance Section

if show_models:
    st.header("🤖 Model Performance")

    st.dataframe(results, use_container_width=True)

    st.success("Best Model: " + best_model_name)

    st.subheader("Actual vs Predicted Price")

    selected_model = st.selectbox(
        "Select Model",
        [
            "Linear Regression",
            "Decision Tree",
            "Random Forest",
            "KNN"
        ]
    )

    if selected_model == "Linear Regression":
        selected_predictions = Y_pred_lr
    elif selected_model == "Decision Tree":
        selected_predictions = Y_pred_dt
    elif selected_model == "Random Forest":
        selected_predictions = Y_pred_rf
    else:
        selected_predictions = Y_pred_knn

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.scatter(Y_test, selected_predictions)
    ax.set_xlabel("Actual Price")
    ax.set_ylabel("Predicted Price")
    ax.set_title("Actual vs Predicted Car Price")

    st.pyplot(fig)


# Car Price Prediction Section

if show_prediction:
    st.header("🚘 Predict Your Car Price")
    st.write("Enter your car details below.")

    col1, col2 = st.columns(2)

    with col1:
        year = st.number_input(
            "Manufacturing Year",
            min_value=1990,
            max_value=2026,
            value=2018
        )

        km_driven = st.number_input(
            "Kilometers Driven",
            min_value=0,
            value=50000
        )

        fuel = st.selectbox(
            "Fuel Type",
            sorted(df["fuel"].unique())
        )

        seller_type = st.selectbox(
            "Seller Type",
            sorted(df["seller_type"].unique())
        )

    with col2:
        transmission = st.selectbox(
            "Transmission",
            sorted(df["transmission"].unique())
        )

        owner = st.selectbox(
            "Owner",
            sorted(df["owner"].unique())
        )

        mileage = st.number_input(
            "Mileage",
            min_value=0.0,
            value=float(df["mileage"].median())
        )

        engine = st.number_input(
            "Engine (CC)",
            min_value=0.0,
            value=float(df["engine"].median())
        )

        max_power = st.number_input(
            "Max Power (bhp)",
            min_value=0.0,
            value=float(df["max_power"].median())
        )

        seats = st.number_input(
            "Seats",
            min_value=1,
            max_value=20,
            value=int(df["seats"].median())
        )

    if st.button("Predict Car Price"):

        new_car = pd.DataFrame({
            "year": [year],
            "km_driven": [km_driven],
            "fuel": [fuel],
            "seller_type": [seller_type],
            "transmission": [transmission],
            "owner": [owner],
            "mileage": [mileage],
            "engine": [engine],
            "max_power": [max_power],
            "seats": [seats]
        })

        new_car = pd.get_dummies(new_car, dtype=int)

        new_car = new_car.reindex(
            columns=X.columns,
            fill_value=0
        )

        new_car_scaled = scaler.transform(new_car)

        if best_model_name == "Linear Regression":
            prediction = best_model.predict(new_car_scaled)
        elif best_model_name == "KNN":
            prediction = best_model.predict(new_car_scaled)
        else:
            prediction = best_model.predict(new_car)

        st.success(
            "Estimated Car Selling Price: ₹ "
            + format(prediction[0], ",.0f")
        )

        prediction_data = pd.DataFrame({
            "Predicted Selling Price": prediction
        })

        st.download_button(
            "Download Prediction",
            prediction_data.to_csv(index=False),
            file_name="car_price_prediction.csv",
            mime="text/csv"
        )

