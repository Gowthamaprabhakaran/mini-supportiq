
import streamlit as st

from predictor import (
    load_distilbert_model,
    predict_customer_query,
    get_top_predictions
)

# Page configuration
st.set_page_config(
    page_title="Mini-SupportIQ",
    page_icon="🤖",
    layout="centered"
)

# Application title
st.title("🤖 Mini-SupportIQ")
st.subheader("Banking Customer Intent Classification")

st.write(
    "Enter a banking-related customer query "
    "to identify the customer's intent."
)


# Load model only once
@st.cache_resource
def load_model():

    return load_distilbert_model()


try:
    tokenizer, model, intent_mapping = load_model()

    st.success("DistilBERT model loaded successfully!")

except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()


# Customer query input
st.markdown("### Customer Query")

query = st.text_area(
    "Enter your query:",
    placeholder="Example: My virtual card is not working",
    height=100
)


# Prediction button
if st.button("Predict Intent", type="primary"):

    if not query.strip():

        st.warning("Please enter a customer query.")

    else:

        with st.spinner("Analyzing customer query..."):

            result = predict_customer_query(
                query,
                tokenizer,
                model,
                intent_mapping
            )

            top_predictions = get_top_predictions(
                query,
                tokenizer,
                model,
                intent_mapping
            )

        # Display prediction
        st.markdown("### Prediction Result")

        st.write("**Predicted Intent:**")
        st.info(result["predicted_intent"])

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Confidence Score",
                f'{result["confidence"]}%'
            )

        with col2:
            st.metric(
                "Prediction Status",
                result["status"]
            )

        # Confidence status
        if result["status"] == "High confidence":
            st.success("High confidence prediction")
        else:
            st.warning("This prediction needs manual review.")

        # Display top 3 predictions
        st.markdown("### Top 3 Predictions")

        for index, prediction in enumerate(top_predictions, start=1):

            st.write(
                f'**{index}. {prediction["intent"]}**'
            )

            st.progress(
                prediction["confidence"] / 100
            )

            st.caption(
                f'Confidence: {prediction["confidence"]}%'
            )


# Footer
st.divider()

st.caption(
    "Mini-SupportIQ | Banking77 Intent Classification "
    "| Powered by DistilBERT"
)
