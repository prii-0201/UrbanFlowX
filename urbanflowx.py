import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from streamlit_option_menu import option_menu

# STEP 1: LOAD RESOURCE
df=pd.read_csv("urbanflowx_dataset.csv")

with st.sidebar:
    selected=option_menu(
        "🚦URBONFLOW",
        options=["Dashboard","Project Description","Dataset","Data Visualization","Prediction","Profile"],
        menu_icon=["🚦"],
        icons=["house","info-circle","table","bar-chart","cpu","person"]
    )
def train_model():
    data = df.copy()

    le_road = LabelEncoder()
    le_weather = LabelEncoder()
    le_zone = LabelEncoder()
    le_day = LabelEncoder()
    le_target = LabelEncoder()

    data["road_type"] = le_road.fit_transform(data["road_type"])
    data["weather_condition"] = le_weather.fit_transform(data["weather_condition"])
    data["area_zone"] = le_zone.fit_transform(data["area_zone"])
    data["day_of_week"] = le_day.fit_transform(data["day_of_week"])
    data["incident_reported"] = data["incident_reported"].astype(int)
    data["congestion_level"] = le_target.fit_transform(data["congestion_level"])

    features = ["hour", "day_of_week", "road_type", "weather_condition", "area_zone",
                "vehicle_count", "signal_phase_duration", "avg_speed_kmph",
                "road_occupancy_pct", "incident_reported"]

    x = data[features]
    y = data["congestion_level"]

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(x_train, y_train)

    pred = model.predict(x_test)
    acc = accuracy_score(y_test, pred)

    encoders = {
        "road_type": le_road,
        "weather_condition": le_weather,
        "area_zone": le_zone,
        "day_of_week": le_day,
        "congestion_level": le_target
    }

    return model, acc, encoders, features

model, acc, encoders, features = train_model()


if selected=="Dashboard":

    st.header("🚦 URBONFLOWX : Road Congestion Analysis")
    st.subheader("Analyze road traffic data and predict congestion levels using Machine Learning")

    total_records = len(df)
    avg_speed = round(df["avg_speed_kmph"].mean(),2)
    total_vehicle = int(df["vehicle_count"].sum())
    incidents = int(df["incident_reported"].sum())

    col1,col2,col3,col4 = st.columns(4)

    col1.metric("📄 Records", total_records)
    col2.metric("🚗 Vehicles", total_vehicle)
    col3.metric("🚀 Avg Speed", f"{avg_speed} km/h")
    col4.metric("⚠ Incidents", incidents)

    st.divider()
    col5, col6 = st.columns(2)

    with col5:
        st.subheader("Urban FlowX Distribution")

        status_count=df["congestion_level"].value_counts()
        st.write(status_count)


if selected=="Project Description":
    st.header("Project Description")

    st.subheader("Problem Statement")
    st.write(""
             "UrbanFlowX is an AI-powered Traffic Congestion Prediction System that uses Machine Learning to analyze traffic conditions and predict congestion levels. The system considers factors such as vehicle count, weather, road type, average speed, road occupancy, and signal duration to classify traffic as Low, Moderate, or Severe. Built with Python, Streamlit, and Random Forest, UrbanFlowX provides interactive dashboards, data analytics, and smart traffic recommendations to support efficient traffic management and smart city initiatives."
             )

    st.subheader("Project Objectives")
    st.write(
       """
             \n-Develop an AI-based system to predict road congestion accurately.
             \n-Analyze historical traffic data using Machine Learning.
            \n-Help commuters choose better travel routes.
            \n-Support traffic authorities in effective traffic planning.
            \n-Reduce travel delays and fuel consumption.
            \n-Improve urban transportation efficiency.
            \n-Contribute to Smart City development.
            """)

    st.subheader("Key Features")
    st.write("""
              \n-🚦 AI-Based Traffic Congestion Prediction
              \n-📊 Interactive Dashboard
              \n-📈 Real-Time Traffic Analytics
              \n-🌦 Weather-Based Analysis
              \n-🚗 Vehicle Count Monitoring
              \n-🛣 Road Occupancy Analysis
              \n-⚡ Average Speed Monitoring
              \n-📍 Area-Wise Traffic Analysis
              \n-📜 Prediction History
              \n-📥 Download Prediction Reports
              \n-🌙 Modern Dark Theme
              \n-📱 Responsive Streamlit Interface
              """)

    st.subheader("Advantages")
    st.write("""
                -Predicts traffic congestion accurately.
                \n-Helps reduce travel time.
                \n-Supports better traffic management.
                \n-Improves route planning.
                \n-Easy-to-use web interface.
                \n-Supports smart city development.
    """
              )


if selected=="Dataset":
    st.header("Dataset Overview")

    st.subheader("Full Dataset")
    st.dataframe(df)

    st.subheader("Shape of Dataset")
    st.write(df.shape)

    st.subheader("Statistical Summary")
    st.write(df.describe())




elif selected=="Data Visualization":
    st.title("Visualization")

    chart=st.selectbox("Select Chart Type",["Bar Chart","Pie Chart","Scatter Plot" ])

    if chart=="Bar Chart":
        fig,ax=plt.subplots()
        df["congestion_level"].value_counts().plot(kind="bar",ax=ax,color="pink")
        ax.set_xlabel("Congestion Level")
        ax.set_ylabel("Count")
        ax.set_title("Congestion Level Count")
        st.pyplot(fig)

    elif chart == "Pie Chart":
        fig, ax = plt.subplots()
        df["road_type"].value_counts().plot(kind="pie", ax=ax, autopct="%1.1f%%")
        ax.set_ylabel("")
        ax.set_title("Road Type Distribution")
        st.pyplot(fig)

    elif chart == "Scatter Plot":
        fig, ax = plt.subplots()
        ax.scatter(df["vehicle_count"], df["avg_speed_kmph"], color="purple", alpha=0.5)
        ax.set_xlabel("Vehicle Count")
        ax.set_ylabel("Average Speed (kmph)")
        ax.set_title("Vehicle Count vs Average Speed")
        st.pyplot(fig)

    elif chart == "Histogram":
        fig, ax = plt.subplots()
        ax.hist(df["avg_speed_kmph"], bins=20, color="orange", edgecolor="black")
        ax.set_xlabel("Average Speed (kmph)")
        ax.set_ylabel("Frequency")
        ax.set_title("Average Speed Distribution")
        st.pyplot(fig)






elif selected == "Prediction":
    st.title("Predict Congestion Level")

    hour = st.slider("Hour of Day", 0, 23, 9)
    day = st.selectbox("Day of Week", df["day_of_week"].unique())
    road = st.selectbox("Road Type", df["road_type"].unique())
    weather = st.selectbox("Weather Condition", df["weather_condition"].unique())
    zone = st.selectbox("Area Zone", df["area_zone"].unique())
    vehicle_count = st.number_input("Vehicle Count", min_value=0, max_value=500, value=100)
    signal_duration = st.number_input("Signal Phase Duration (sec)", min_value=0, max_value=200, value=30)
    speed = st.number_input("Average Speed (kmph)", min_value=0.0, max_value=150.0, value=40.0)
    occupancy = st.number_input("Road Occupancy %", min_value=0.0, max_value=100.0, value=30.0)
    incident = st.selectbox("Incident Reported", ["No", "Yes"])


    if st.button("Predict"):
        day_enc = encoders["day_of_week"].transform([day])[0]
        road_enc = encoders["road_type"].transform([road])[0]
        weather_enc = encoders["weather_condition"].transform([weather])[0]
        zone_enc = encoders["area_zone"].transform([zone])[0]
        incident_val = 1 if incident == "Yes"\
            else 0

        input_data = [[hour, day_enc, road_enc, weather_enc, zone_enc,
                        vehicle_count, signal_duration, speed, occupancy, incident_val]]

        result = model.predict(input_data)
        result_label = encoders["congestion_level"].inverse_transform(result)[0]

        if result_label == "low":
            st.success(f"Predicted Congestion Level: {result_label.upper()}")
            st.balloons()
        elif result_label == "moderate":
            st.warning(f"Predicted Congestion Level: {result_label.upper()}")
            st.balloons()
        else:
            st.error(f"Predicted Congestion Level: {result_label.upper()}")


if selected=="Profile":
    st.header("👤 My Profile")

    st.info("UrbanFlowX Developer Information")

    st.write("**👤 Full Name :** Prisha Gorasia")
    st.write("**🎓 Education :** B.E. Information Technology")
    st.write("**🏫 Institute :** SAL College of Engineering")
    st.write("**📍 University :** Gujarat Technological University (GTU)")
    st.write("**💼 Internship Domain :** Data Analytics & Machine Learning")
    st.write("**🏢 Organization :** Infolabz IT Services Pvt. Ltd.")
    st.write("**🚦 Current Project :** UrbanFlowX - Intelligent Road Congestion Analyzer")
    st.write("**🗂 Dataset :** Urban Traffic Congestion Dataset")

    st.divider()

  