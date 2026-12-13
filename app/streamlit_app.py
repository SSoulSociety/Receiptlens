"""Streamlit web app.

    streamlit run app/streamlit_app.py
"""

import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from receiptlens import store  # noqa: E402
from receiptlens.config import get_settings  # noqa: E402
from receiptlens.extract import ExtractionError  # noqa: E402
from receiptlens.pipeline import InputError, process  # noqa: E402

st.set_page_config(page_title="ReceiptLens", page_icon="🧾", layout="wide")
settings = get_settings()

METHODS = {
    "Hybrid: image + Docling text (main)": "hybrid",
    "Vision model only (ablation)": "vlm",
    "Docling text + small LLM (first design)": "docling",
    "Tesseract + regex (baseline)": "baseline",
}

st.title("🧾 ReceiptLens")
st.caption(f"Vision model: {settings.vlm_model} · Text LLM: {settings.llm_model} · Ollama: {settings.ollama_base_url}")
tab_read, tab_spending = st.tabs(["Read a receipt", "Spending"])

with tab_read:
    left, right = st.columns([1, 1.4])
    with left:
        uploaded = st.file_uploader("Receipt photo (JPG or PNG)", type=["jpg", "jpeg", "png"])
        method_label = st.radio("Method", list(METHODS), horizontal=False)
        if uploaded:
            st.image(uploaded, use_container_width=True)
        run = st.button("Read receipt", type="primary", disabled=uploaded is None)

    with right:
        if run and uploaded:
            suffix = Path(uploaded.name).suffix.lower()
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(uploaded.getvalue())
            try:
                with st.spinner("Reading the receipt..."):
                    result = process(tmp.name, method=METHODS[method_label], settings=settings)
                st.session_state["result"] = result
                st.session_state["file_name"] = uploaded.name
            except (InputError, ExtractionError, RuntimeError) as e:
                st.session_state.pop("result", None)
                st.error(str(e))
            finally:
                Path(tmp.name).unlink(missing_ok=True)

        result = st.session_state.get("result")
        if result:
            r = result.receipt
            if result.problems:
                st.warning("**Needs review**\n\n" + "\n".join(f"- {p}" for p in result.problems))
            else:
                st.success("The numbers add up.")

            st.subheader("Items")
            st.dataframe(
                pd.DataFrame([i.model_dump() for i in r.items], columns=["name", "quantity", "price"]),
                use_container_width=True,
                hide_index=True,
            )
            cols = st.columns(5)
            for col, (label, value) in zip(
                cols,
                [("Subtotal", r.subtotal), ("Tax", r.tax), ("Service", r.service), ("Discount", r.discount), ("Total", r.total)],
            ):
                col.metric(label, "–" if value is None else f"{value:,.0f}")

            st.caption("Time: " + ", ".join(f"{k.removesuffix('_s')} {v:.1f} s" for k, v in result.timings.items()))
            if result.ocr_text:
                with st.expander("Text read from the image"):
                    st.code(result.ocr_text, language="markdown")

            if st.button("Save to my spending"):
                rid = store.save_receipt(
                    settings.db_path, st.session_state["file_name"], result.method, r, result.problems
                )
                st.toast(f"Saved as receipt #{rid}")

with tab_spending:
    receipts = store.list_receipts(settings.db_path)
    if not receipts:
        st.info("No receipts saved yet. Read a receipt and press “Save to my spending”.")
    else:
        df = pd.DataFrame(receipts)
        df["day"] = pd.to_datetime(df["created_at"]).dt.date
        c1, c2, c3 = st.columns(3)
        c1.metric("Receipts", len(df))
        c2.metric("Total spending", f"{df['total'].fillna(0).sum():,.0f}")
        c3.metric("Need review", int(df["needs_review"].sum()))

        st.subheader("Spending per day")
        st.bar_chart(df.groupby("day")["total"].sum())

        items = pd.DataFrame(store.list_items(settings.db_path))
        if not items.empty:
            st.subheader("Most expensive items")
            st.dataframe(
                items.sort_values("price", ascending=False).head(10)[["name", "quantity", "price"]],
                use_container_width=True,
                hide_index=True,
            )

        st.subheader("All receipts")
        st.dataframe(
            df[["id", "created_at", "file_name", "method", "total", "needs_review"]],
            use_container_width=True,
            hide_index=True,
        )
