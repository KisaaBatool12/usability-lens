import streamlit as st

from app_core import engine, ui

M = engine.manifest()
ui.header("About this research",
          "A research demonstrator for the MS thesis on mining mobile app reviews for the automated identification of "
          "fine-grained usability concerns.", eyebrow="MS Software Engineering · FAST-NUCES")

c1, c2 = st.columns([1.3, 1], gap="large")
with c1:
    st.markdown("""
#### How it works
1. **Dataset.** Reviews of {apps} apps from Google Play and the App Store were labelled with 13 usability
   sub-characteristics from ISO/IEC 9126, ISO/IEC 25010:2023 and FURPS+, plus *No Concern*. Labels were checked by
   student annotators and then validated by three experts (one academic, two from industry).
2. **Models.** BERT, DistilBERT, RoBERTa (base and large), DeBERTa-v3, ELECTRA and three small language models were
   fine-tuned with class-weighted loss, with and without memory-efficient (Flash) attention.
3. **Deployment.** The best models that fit free CPU hosting were exported to ONNX and, where this kept accuracy, compressed to 8-bit integers.
   The compressed models were re-tested on the full test set before deployment (see *Model performance*).
4. **Recommendations.** Each label links to recommended design actions drawn from established usability practice
   (ISO 9241-110 dialogue principles and Nielsen's heuristics). In the app report, concerns are ranked by number of
   complaints, severity and model confidence.
""".format(apps=M.get("n_apps") or "many"))
with c2:
    st.markdown("""
#### Limitations
- One label per review: reviews that raise two concerns get the most likely one (the runner-up is shown when the
  model is unsure).
- English reviews only.
- *Tone* (complaint or praise) comes from a simple word-list method (VADER), not from the trained models.
- Recommended actions are expert-curated guidance attached to each label; the models do not generate them.
- The explanation removes one word at a time; it shows what the model relies on, not why the review is right or wrong.
- The small language models are not deployed because they need a GPU.
""")
    st.markdown("#### Built with")
    st.markdown("PyTorch and Hugging Face Transformers (training) · ONNX Runtime and Tokenizers (inference) · "
                "scikit-learn · Plotly · Streamlit")
st.caption(f"Model bundle created {M.get('created', '')}.")

ui.footer()
