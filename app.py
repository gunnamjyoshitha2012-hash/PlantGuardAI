
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="PlantGuard AI",
    page_icon="🏭",
    layout="wide"
)

st.title("🏭 PlantGuard AI")
st.subheader("AI-Enabled Production Disruption Early Warning System")

st.caption("Predictive monitoring | Root cause analysis | Business impact")

# ---------------- MODEL TRAINING ----------------

@st.cache_resource
def train_model():

    np.random.seed(42)
    n = 3000

    data = pd.DataFrame({
        "temperature": np.random.normal(70, 15, n),
        "vibration": np.random.normal(5, 2, n),
        "downtime": np.random.uniform(0, 10, n),
        "material": np.random.uniform(0, 100, n),
        "quality": np.random.uniform(0, 15, n),
        "workforce": np.random.uniform(50, 100, n),
        "demand": np.random.uniform(50, 120, n),
        "maintenance": np.random.randint(0, 15, n)
    })

    score = (
        (data.temperature > 85).astype(int) * 2 +
        (data.vibration > 7).astype(int) * 2 +
        (data.downtime > 6).astype(int) * 2 +
        (data.material < 25).astype(int) * 2 +
        (data.quality > 10).astype(int) * 2 +
        (data.workforce < 65).astype(int) +
        (data.demand > 105).astype(int) +
        (data.maintenance > 8).astype(int)
    )

    data["disruption"] = (score >= 4).astype(int)

    features = [
        "temperature", "vibration", "downtime",
        "material", "quality", "workforce",
        "demand", "maintenance"
    ]

    X_train, X_test, y_train, y_test = train_test_split(
        data[features],
        data["disruption"],
        test_size=0.2,
        random_state=42,
        stratify=data["disruption"]
    )

    model = RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    accuracy = accuracy_score(
        y_test,
        model.predict(X_test)
    )

    return model, data, features, accuracy


model, data, features, accuracy = train_model()

# ---------------- HELPER FUNCTIONS ----------------

def classify_risk(probability):

    if probability >= 70:
        return "HIGH"

    elif probability >= 35:
        return "MEDIUM"

    return "LOW"


def analyze_machine(row):

    causes = []
    actions = []

    if row["temperature"] > 85:
        causes.append("High machine temperature")
        actions.append("Inspect cooling system and temperature sensors")

    if row["vibration"] > 7:
        causes.append("Abnormal machine vibration")
        actions.append("Inspect bearings, alignment and rotating parts")

    if row["downtime"] > 6:
        causes.append("Excessive machine downtime")
        actions.append("Investigate recurring machine stoppages")

    if row["material"] < 25:
        causes.append("Low raw material availability")
        actions.append("Arrange raw material replenishment")

    if row["quality"] > 10:
        causes.append("High quality defect rate")
        actions.append("Perform quality inspection")

    if row["workforce"] < 65:
        causes.append("Workforce shortage")
        actions.append("Arrange additional workforce")

    if row["demand"] > 105:
        causes.append("High production demand")
        actions.append("Review production capacity and shift planning")

    if row["maintenance"] > 8:
        causes.append("Maintenance overdue indicator")
        actions.append("Schedule preventive maintenance")

    if not causes:
        causes.append("No abnormal threshold detected")
        actions.append("Continue routine machine monitoring")

    return causes, actions


# ---------------- SIDEBAR ----------------

st.sidebar.title("🏭 PlantGuard Controls")

page = st.sidebar.radio(
    "Select Module",
    [
        "Production Dashboard",
        "Live AI Simulator",
        "Machine Inspection",
        "Model Information"
    ]
)

# ---------------- MACHINE DATA ----------------

np.random.seed(10)

machines = data.sample(20).copy()
machines = machines.reset_index(drop=True)

machines.insert(
    0,
    "Machine",
    [f"M-{i:03d}" for i in range(1, 21)]
)

machines["Risk Probability"] = (
    model.predict_proba(machines[features])[:, 1] * 100
)

machines["Risk Level"] = machines[
    "Risk Probability"
].apply(classify_risk)

machines["Recommended Action"] = machines.apply(
    lambda row: "; ".join(analyze_machine(row)[1]),
    axis=1
)

# ---------------- DASHBOARD ----------------

if page == "Production Dashboard":

    st.header("📊 Production Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Machines", len(machines))

    c2.metric(
        "Healthy Machines",
        len(machines[machines["Risk Level"] == "LOW"])
    )

    c3.metric(
        "Medium Risk",
        len(machines[machines["Risk Level"] == "MEDIUM"])
    )

    c4.metric(
        "High Risk",
        len(machines[machines["Risk Level"] == "HIGH"])
    )

    st.divider()

    st.subheader("⚙️ Machine Monitoring")

    st.dataframe(
        machines[
            [
                "Machine", "temperature", "vibration",
                "downtime", "material", "quality",
                "Risk Probability", "Risk Level"
            ]
        ],
        use_container_width=True
    )

    st.subheader("📈 Disruption Risk Analysis")

    fig = px.bar(
        machines,
        x="Machine",
        y="Risk Probability",
        color="Risk Level",
        color_discrete_map={
            "LOW": "green",
            "MEDIUM": "orange",
            "HIGH": "red"
        },
        title="Machine-wise Disruption Risk"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("🚨 Priority Alerts")

    high_risk = machines[
        machines["Risk Level"] == "HIGH"
    ]

    if len(high_risk) > 0:

        for _, row in high_risk.iterrows():

            st.error(
                f"{row['Machine']} | "
                f"Risk: {row['Risk Probability']:.1f}% | "
                f"{row['Recommended Action']}"
            )

    else:
        st.success("No high-risk machines detected.")

    st.download_button(
        "📥 Download Production Report",
        machines.to_csv(index=False),
        "PlantGuard_Report.csv",
        "text/csv"
    )


# ---------------- LIVE AI SIMULATOR ----------------

elif page == "Live AI Simulator":

    st.header("🧪 Live Machine Disruption Simulator")

    st.write(
        "Change machine operating conditions "
        "to simulate possible production disruptions."
    )

    machine_name = st.text_input(
        "Machine ID",
        "M-TEST-001"
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Machine Conditions")

        temperature = st.slider(
            "Temperature (°C)", 30, 120, 70
        )

        vibration = st.slider(
            "Vibration Level", 0.0, 15.0, 5.0
        )

        downtime = st.slider(
            "Downtime (hours)", 0.0, 10.0, 2.0
        )

        material = st.slider(
            "Material Availability (%)", 0, 100, 80
        )

    with right:

        st.subheader("Production Conditions")

        quality = st.slider(
            "Quality Defect Rate (%)", 0.0, 15.0, 3.0
        )

        workforce = st.slider(
            "Workforce Availability (%)", 50, 100, 90
        )

        demand = st.slider(
            "Production Demand (%)", 50, 120, 90
        )

        maintenance = st.slider(
            "Days Since Maintenance", 0, 14, 3
        )

    st.divider()

    # Create prediction input

    machine_input = pd.DataFrame([{
        "temperature": temperature,
        "vibration": vibration,
        "downtime": downtime,
        "material": material,
        "quality": quality,
        "workforce": workforce,
        "demand": demand,
        "maintenance": maintenance
    }])

    probability = model.predict_proba(
        machine_input[features]
    )[0][1] * 100

    risk = classify_risk(probability)

    causes, actions = analyze_machine(
        machine_input.iloc[0]
    )

    # Results

    st.subheader("🤖 AI Prediction Results")

    a, b, c = st.columns(3)

    a.metric("Disruption Probability", f"{probability:.1f}%")

    b.metric("Risk Classification", risk)

    c.metric("Machine", machine_name)

    if risk == "HIGH":

        st.error(
            "🚨 HIGH RISK ALERT: Immediate machine inspection recommended!"
        )

    elif risk == "MEDIUM":

        st.warning(
            "⚠️ MEDIUM RISK: Monitor machine conditions carefully."
        )

    else:

        st.success(
            "✅ LOW RISK: Machine conditions are currently within safer limits."
        )

    st.progress(int(probability))

    # Root cause analysis

    st.divider()

    st.subheader("🔍 Root Cause Analysis")

    st.write("Possible contributing factors:")

    for cause in causes:
        st.write("•", cause)

    # Recommended actions

    st.subheader("🛠️ AI Recommended Actions")

    for action in actions:
        st.info("✓ " + action)

    # Business impact estimation

    st.divider()

    st.subheader("💰 Estimated Business Impact")

    st.caption(
        "Illustrative estimates based on adjustable planning assumptions, "
        "not actual factory financial records."
    )

    hourly_production = st.number_input(
        "Production capacity (units/hour)",
        min_value=1,
        max_value=10000,
        value=100
    )

    cost_per_unit = st.number_input(
        "Value per production unit (₹)",
        min_value=1,
        max_value=1000000,
        value=500
    )

    lost_units = int(downtime * hourly_production)

    estimated_loss = lost_units * cost_per_unit

    x, y = st.columns(2)

    x.metric("Potential Lost Production", f"{lost_units} units")

    y.metric("Estimated Production Value at Risk", f"₹{estimated_loss:,}")

    st.caption(
        "This estimate assumes the full downtime affects production "
        "at the entered hourly capacity."
    )

    # Download simulation

    result = machine_input.copy()

    result.insert(0, "Machine", machine_name)
    result["Risk Probability"] = round(probability, 2)
    result["Risk Level"] = risk
    result["Root Causes"] = "; ".join(causes)
    result["Recommended Actions"] = "; ".join(actions)
    result["Estimated Lost Units"] = lost_units
    result["Estimated Value at Risk"] = estimated_loss

    st.download_button(
        "📥 Download AI Analysis Report",
        result.to_csv(index=False),
        "PlantGuard_AI_Analysis.csv",
        "text/csv"
    )


# ---------------- MACHINE INSPECTION ----------------

elif page == "Machine Inspection":

    st.header("🔎 Individual Machine Inspection")

    selected = st.selectbox(
        "Select Machine",
        machines["Machine"]
    )

    row = machines[
        machines["Machine"] == selected
    ].iloc[0]

    causes, actions = analyze_machine(row)

    a, b, c = st.columns(3)

    a.metric("Temperature", f"{row['temperature']:.1f} °C")

    b.metric("Vibration", f"{row['vibration']:.2f}")

    c.metric(
        "Disruption Probability",
        f"{row['Risk Probability']:.1f}%"
    )

    st.write("Risk Level:", row["Risk Level"])

    st.subheader("Root Cause Analysis")

    for cause in causes:
        st.write("•", cause)

    st.subheader("Recommended Actions")

    for action in actions:
        st.info(action)


# ---------------- MODEL INFORMATION ----------------

elif page == "Model Information":

    st.header("🧠 AI Model Information")

    st.write("Algorithm: Random Forest Classifier")

    st.write("Training records:", len(data))

    st.write("Input features:", len(features))

    st.write("Test accuracy on synthetic data:", f"{accuracy * 100:.2f}%")

    st.write("Number of decision trees: 150")

    st.info(
        "This prototype uses synthetic manufacturing data and "
        "simulated disruption labels. Real factory deployment "
        "requires validated operational data."
    )

    importance = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    }).sort_values(
        "Importance",
        ascending=False
    )

    fig = px.bar(
        importance,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Model Feature Importance"
    )

    st.plotly_chart(fig, use_container_width=True)

# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "PlantGuard AI | Manufacturing Hackathon Prototype | "
    "Predictive Production Monitoring"
)
