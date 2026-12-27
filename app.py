
import streamlit as st
import pandas as pd
import joblib
import os

from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

# =========================================
# 1. PAGE CONFIGURATION
# =========================================

st.set_page_config(
    page_title="Customer Support AI",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Customer Support AI Assistant")
st.write(
    "AI-powered customer message classification "
    "and support response recommendation."
)

# =========================================
# 2. LOAD MACHINE LEARNING MODEL
# =========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "Models", "best_intent_model.pkl"
)

VECTORIZER_PATH = os.path.join(
    BASE_DIR, "Models", "tfidf_vectorizer.pkl"
)

@st.cache_resource
def load_models():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer

try:
    model, tfidf = load_models()
except Exception as e:
    st.error(f"Could not load ML model files: {e}")
    st.stop()

# =========================================
# 3. MYSQL DATABASE CONNECTION
# =========================================

@st.cache_resource
def get_database_connection():

    config = st.secrets["mysql"]

    connection_url = URL.create(
        "mysql+pymysql",
        username=config["username"],
        password=config["password"],
        host=config["host"],
        port=int(config["port"]),
        database=config["database"]
    )

    return create_engine(
        connection_url,
        pool_pre_ping=True
    )

try:
    engine = get_database_connection()

    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))

    database_connected = True

except Exception as e:
    database_connected = False
    st.error(f"MySQL connection failed: {e}")

# =========================================
# 4. DASHBOARD METRICS
# =========================================

if database_connected:

    try:
        with engine.connect() as connection:

            total_records = connection.execute(
                text(
                    "SELECT COUNT(*) FROM customer_support_data"
                )
            ).scalar()

            total_categories = connection.execute(
                text(
                    "SELECT COUNT(DISTINCT category) "
                    "FROM customer_support_data"
                )
            ).scalar()

            total_intents = connection.execute(
                text(
                    "SELECT COUNT(DISTINCT intent) "
                    "FROM customer_support_data"
                )
            ).scalar()

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Records", f"{total_records:,}")
        col2.metric("Categories", total_categories)
        col3.metric("Customer Intents", total_intents)

    except Exception as e:
        st.error(f"Dashboard data error: {e}")

# =========================================
# 5. CUSTOMER MESSAGE PREDICTION
# =========================================

st.divider()

st.header("Customer Message Analysis")

customer_message = st.text_area(
    "Enter your customer message:",
    placeholder="Example: I want to cancel my order",
    height=120
)

if st.button("Predict Customer Intent", type="primary"):

    if not database_connected:
        st.error("Please check your MySQL connection.")

    elif not customer_message.strip():
        st.warning("Please enter a customer message.")

    else:
        try:
            # Convert message into TF-IDF features
            message_features = tfidf.transform(
                [customer_message]
            )

            # Predict customer intent
            predicted_intent = model.predict(
                message_features
            )[0]

            st.success("Prediction completed successfully!")

            st.subheader("AI Prediction")

            st.write("**Customer Message:**")
            st.write(customer_message)

            st.write("**Predicted Customer Intent:**")

            st.markdown(
                f"### `{predicted_intent}`"
            )

            # Retrieve a response associated with intent
            query = text("""
                SELECT response
                FROM customer_support_data
                WHERE intent = :intent
                ORDER BY RAND()
                LIMIT 1
            """)

            with engine.connect() as connection:
                result = connection.execute(
                    query,
                    {"intent": predicted_intent}
                ).fetchone()

            st.subheader("Suggested Support Response")

            if result:
                st.info(result[0])
            else:
                st.warning(
                    "No matching support response found."
                )

        except Exception as e:
            st.error(f"Prediction error: {e}")

# =========================================
# 6. CATEGORY DISTRIBUTION
# =========================================

if database_connected:

    st.divider()
    st.header("Customer Support Analytics")

    try:
        category_df = pd.read_sql(
            """
            SELECT category, COUNT(*) AS total
            FROM customer_support_data
            GROUP BY category
            ORDER BY total DESC
            """,
            engine
        )

        st.subheader("Customer Support Category Distribution")

        st.bar_chart(
            category_df.set_index("category")
        )

        st.subheader("Category Data")

        st.dataframe(
            category_df,
            use_container_width=True,
            hide_index=True
        )

    except Exception as e:
        st.error(f"Analytics error: {e}")

st.divider()

st.caption(
    "Customer Support AI | Python | NLP | Machine Learning "
    "| MySQL | Streamlit"
)
