import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Título inicial
st.title("Predicción de Costos de Actividades")

# Imagen ilustrativa
st.image("gastos.jpg", caption="Estimación de costos según presupuesto, tiempo y personas.")

st.header("Datos de evaluación")

# Función para capturar inputs del usuario
def user_input_features(df):
    presupuesto = st.number_input("Presupuesto", min_value=0.0, value=100.0)
    tiempo = st.number_input("Tiempo invertido (minutos)", min_value=0.0, value=60.0)
    personas = st.number_input("No. de personas", min_value=1, value=1)

    # Inputs categóricos (se usan directamente como texto)
    tipo = st.selectbox("Tipo", df["Tipo"].unique())
    momento = st.selectbox("Momento", df["Momento"].unique())

    user_input_data = {
        "Presupuesto": presupuesto,
        "Tiempo invertido": tiempo,
        "No. de personas": personas,
        "Tipo": tipo,
        "Momento": momento
    }

    return pd.DataFrame(user_input_data, index=[0])

# Subir archivo CSV
archivo = st.file_uploader("Datos4.csv", type=["csv"])

if archivo is not None:
    df = pd.read_csv(archivo)

    # Vista previa para confirmar que las columnas existen
    st.write("Vista previa de tus datos:")
    st.write(df.head())

    # Validación de columnas
    required_cols = ["Presupuesto","Tiempo invertido","No. de personas","Tipo","Momento","Costo"]
    if all(col in df.columns for col in required_cols):

        # Variables
        y = df["Costo"]
        X_num = df[["Presupuesto","Tiempo invertido","No. de personas"]]
        X_cat = pd.get_dummies(df[["Tipo","Momento"]])
        X = pd.concat([X_num, X_cat], axis=1)

        # Entrenar modelo
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=1613838)
        LR = LinearRegression()
        LR.fit(X_train, y_train)

        st.write("Modelo entrenado con éxito ✅")
        st.write(f"R² del modelo: {LR.score(X_test, y_test):.2f}")

        # Datos del usuario
        df_input = user_input_features(df)

        # Convertir input a vector con dummies
        X_input_num = df_input[["Presupuesto","Tiempo invertido","No. de personas"]]
        X_input_cat = pd.get_dummies(df_input[["Tipo","Momento"]])

        # Alinear columnas con entrenamiento
        X_input = pd.concat([X_input_num, X_input_cat], axis=1)
        X_input = X_input.reindex(columns=X.columns, fill_value=0)

        # Predicción
        pred = LR.predict(X_input)[0]
        st.subheader("Predicción")
        st.success(f"El costo estimado es: {pred:.2f}")
    else:
        st.error("Tu archivo CSV no tiene todas las columnas necesarias.")
else:
    st.write("Datos4.csv")

