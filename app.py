import streamlit as st

from src.alternatives import AlternativeFinder
from src.gemini_service import identify_medicine, suggest_alternatives
from src.interactions import Checker
from src.llm import explain

st.set_page_config(
    page_title="Dawa — Drug Alternatives & Interaction Checker",
    page_icon="💊",
    layout="wide",
)

if "screen" not in st.session_state:
    st.session_state.screen = "home"


@st.cache_resource
def load_services():
    checker = Checker.load()
    finder = AlternativeFinder(checker.products)
    return checker, finder


try:
    checker, finder = load_services()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.info("Build the processed data first: `python -m src.preparation`")
    st.stop()


def go_to(screen_name: str):
    st.session_state.screen = screen_name


def show_identification(res: dict, fallback_name: str | None = None):
    status = res.get("status")

    if status == "identified":
        st.success(
            f"Identified: **{res.get('brand_name') or fallback_name or 'Medicine'}** "
            f"(Confidence: {res.get('confidence', 0):.0%})"
        )
        ingredients = res.get("active_ingredients") or []
        strengths = res.get("strength") or []
        st.write("**Active Ingredients:**", ", ".join(ingredients) if ingredients else "—")
        st.write("**Strength:**", ", ".join(strengths) if strengths else "—")
        st.write("**Dosage Form:**", res.get("dosage_form") or "Not specified")
        st.write("**Approximate Price:**", res.get("approximate_price") or "Not available / varies")
        if res.get("reason"):
            st.caption(res["reason"])
        st.warning(
            "Informational/guidance only — approximate prices may vary, and active "
            "ingredients/dosage must be verified with a licensed pharmacist or physician."
        )
    elif status == "unknown":
        st.info(res.get("reason") or "Could not identify the medicine with sufficient confidence.")
    else:
        st.error(res.get("reason") or "An error occurred while identifying the medicine.")


def render_gemini_fallback(
    state_key: str,
    medicine_name: str | None = None,
    uploaded_file=None,
    title: str = "Not found locally? Identify with Gemini (Name or Image)",
):
    result_key = f"{state_key}_result"
    sig_key = f"{state_key}_sig"

    clean_name = (
        medicine_name.strip()
        if isinstance(medicine_name, str) and medicine_name.strip()
        else None
    )
    image_bytes = uploaded_file.getvalue() if uploaded_file is not None else None
    mime_type = uploaded_file.type if uploaded_file is not None else None

    input_sig = (clean_name, mime_type, len(image_bytes) if image_bytes else 0)
    if st.session_state.get(sig_key) != input_sig:
        st.session_state.pop(result_key, None)
        st.session_state[sig_key] = input_sig

    has_result = result_key in st.session_state
    has_input = clean_name is not None or uploaded_file is not None

    with st.expander(title, expanded=has_result):
        if uploaded_file is not None:
            st.image(uploaded_file, caption="Uploaded medicine package", width="stretch")

        if not has_input:
            st.caption("Enter a medicine name above or upload a package image first.")

        if st.button("Identify Medicine", key=f"{state_key}_btn", disabled=not has_input):
            with st.spinner("Identifying medicine via Gemini..."):
                st.session_state[result_key] = identify_medicine(
                    medicine_name=clean_name,
                    image_bytes=image_bytes,
                    mime_type=mime_type,
                )

        res = st.session_state.get(result_key)
        if res:
            show_identification(res, clean_name)


def render_gemini_alternatives(state_key: str, medicine_name: str, active_ingredients=None):
    result_key = f"{state_key}_result"
    sig_key = f"{state_key}_sig"
    sig = (medicine_name, tuple(active_ingredients or ()))
    if st.session_state.get(sig_key) != sig:
        st.session_state.pop(result_key, None)
        st.session_state[sig_key] = sig

    if st.button("Suggest alternatives with Gemini", key=f"{state_key}_btn"):
        with st.spinner("Finding alternatives via Gemini..."):
            st.session_state[result_key] = suggest_alternatives(
                medicine_name=medicine_name,
                active_ingredients=list(active_ingredients or []),
            )

    res = st.session_state.get(result_key)
    if not res:
        return

    if res.get("status") == "found":
        st.success("Gemini alternative suggestions (not verified against the local database):")
        for alt in res.get("alternatives", []):
            price = alt.get("price_estimate") or "price varies"
            notes = alt.get("notes") or ""
            st.write(f"• **{alt['brand_name']}** — {price}. {notes}".strip())
        st.warning(
            "AI-generated and unverified — check active ingredients, strength, dosage form "
            "and availability with a licensed pharmacist or physician."
        )
    else:
        st.warning(
            res.get("reason")
            or "Could not retrieve alternative suggestions right now. "
               "Please consult a pharmacist with the active ingredients shown above."
        )


def resolve_side(drug_local, gemini_key: str, typed: str | None):

    if drug_local:
        p = checker.product(drug_local)
        return {"label": drug_local, "ing": frozenset(p["ingredients"]),
                "unmatched": list(p["unmatched"]), "source": "local", "raw": None}

    res = st.session_state.get(f"{gemini_key}_result")
    if res and res.get("status") == "identified" and res.get("active_ingredients"):
        ing, unmatched = checker.resolve_ingredients(res["active_ingredients"])
        label = res.get("brand_name") or (typed or "").strip() or "Medicine"
        return {"label": label, "ing": ing, "unmatched": unmatched,
                "source": "gemini", "raw": res["active_ingredients"]}
    return None


def render_home_screen():
    st.title("💊 Dawa")
    st.caption("Check potential drug–drug interactions and explore local medicine alternatives.")
    st.warning(
        "For educational and informational purposes only. Always consult a doctor or "
        "pharmacist before changing or combining medications."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Find Alternatives")
        st.write(
            "Search for a medication and explore alternatives sharing active ingredients, "
            "with online AI lookup fallback."
        )
        if st.button("Open Alternative Finder", key="go_alt", width="stretch"):
            go_to("alternatives")
            st.rerun()

    with col2:
        st.subheader("Check Interactions")
        st.write(
            "Select two medications to inspect potential interactions, with online AI "
            "identification for unknown items."
        )
        if st.button("Open Interaction Checker", key="go_ddi", width="stretch"):
            go_to("interactions")
            st.rerun()


def render_alternatives_screen():
    if st.button("← Back to Home", key="back_from_alt"):
        go_to("home")
        st.rerun()

    st.header("Find Medicine Alternatives")

    query = st.text_input(
        "Enter medicine name",
        placeholder="e.g., Brufen, Panadol, Augmentin, Congestal...",
        key="alt_query",
    )
    uploaded_img = st.file_uploader(
        "Upload package image (optional)",
        type=["jpg", "jpeg", "png", "webp"],
        key="alt_img",
    )
    clean_name = query.strip() if isinstance(query, str) and query.strip() else None

    render_gemini_fallback(
        state_key="alt_gemini",
        medicine_name=query,
        uploaded_file=uploaded_img,
        title="Identify with Gemini (name or image)",
    )

    st.divider()

    matches = checker.search(clean_name) if clean_name else []

    if matches:
        selected_drug = st.selectbox(
            "Matching medicines in local database",
            options=matches,
            key="alt_selected_drug",
        )
        if st.button("Check Alternatives", key="run_alt_btn"):
            with st.spinner("Searching for alternatives..."):
                st.session_state["alt_saved"] = {
                    "drug": selected_drug,
                    "res": finder.find(selected_drug),
                }

        saved = st.session_state.get("alt_saved")
        if saved and saved["drug"] == selected_drug:
            items = saved["res"].get("alternatives", [])
            if items:
                st.dataframe(items, width="stretch")
            else:
                reason = (saved["res"].get("reason") or "No local alternatives found").rstrip(".")
                st.info(f"{reason}. You can ask Gemini for online suggestions.")
                product = checker.product(selected_drug)
                render_gemini_alternatives(
                    "alt_gemini_alts", selected_drug, list(product["ingredients"])
                )
    elif clean_name:
        st.info("Not found in the local database.")
        render_gemini_alternatives("alt_gemini_alts_name", clean_name)


def render_ddi_result(saved: dict):
    result = saved["result"]
    status = result.get("status")
    interactions = result.get("interactions") or []
    shared = result.get("shared_ingredients") or []
    unknown = result.get("unknown") or []
    unknown_items = [ing for _, lst in unknown for ing in (lst or [])]

    if status == "interaction":
        show = st.error if result.get("max_level", 0) >= 3 else st.warning
        show("There is a documented drug interaction between the two medications.")
        for item in interactions:
            st.write(
                f"• **{item.get('a')}** with **{item.get('b')}** "
                f"(Severity: {item.get('level_label') or item.get('level_num')}): "
                f"{item.get('mechanism') or item.get('description')}"
            )
    elif status == "none_found":
        st.success(
            "No drug interaction between the two medications has been recorded "
            "in the database. This does not guarantee the combination is safe."
        )
    else:
        st.info(
            "A complete assessment cannot be made because some ingredients "
            "are not in the database."
        )

    if unknown_items:
        st.caption("Unrecognized components (not checked): " + ", ".join(unknown_items))

    if shared:
        st.warning(
            "Note: Both medications contain the same active ingredient: " + ", ".join(shared)
        )

    if saved.get("explanation"):
        st.markdown("### Summary Explanation")
        st.write(saved["explanation"])
    elif saved.get("explanation_error"):
        st.caption(f"Explanation unavailable: {saved['explanation_error']}")


def render_interactions_screen():
    if st.button("← Back to Home", key="back_from_ddi"):
        go_to("home")
        st.rerun()

    st.header("Drug–Drug Interaction Checker")

    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("First Medicine")
        q_a = st.text_input("Medicine A name", placeholder="e.g., Aspirin", key="ddi_q_a")
        img_a = st.file_uploader(
            "Medicine A image (optional)", type=["jpg", "jpeg", "png", "webp"], key="ddi_img_a",
        )
        q_a_clean = (q_a or "").strip()
        matches_a = checker.search(q_a_clean) if q_a_clean else []
        drug_a = (
            st.selectbox("Select Medicine A", options=matches_a, key="ddi_sel_a")
            if matches_a else None
        )
        if not matches_a:
            render_gemini_fallback(
                state_key="ddi_a_gemini",
                medicine_name=q_a,
                uploaded_file=img_a,
                title="Medicine A not found locally? Identify with Gemini",
            )

    with col_b:
        st.subheader("Second Medicine")
        q_b = st.text_input("Medicine B name", placeholder="e.g., Ibuprofen", key="ddi_q_b")
        img_b = st.file_uploader(
            "Medicine B image (optional)", type=["jpg", "jpeg", "png", "webp"], key="ddi_img_b",
        )
        q_b_clean = (q_b or "").strip()
        matches_b = checker.search(q_b_clean) if q_b_clean else []
        drug_b = (
            st.selectbox("Select Medicine B", options=matches_b, key="ddi_sel_b")
            if matches_b else None
        )
        if not matches_b:
            render_gemini_fallback(
                state_key="ddi_b_gemini",
                medicine_name=q_b,
                uploaded_file=img_b,
                title="Medicine B not found locally? Identify with Gemini",
            )

    st.divider()

    side_a = resolve_side(drug_a, "ddi_a_gemini", q_a)
    side_b = resolve_side(drug_b, "ddi_b_gemini", q_b)

    if side_a and side_b:
        for tag, side in (("A", side_a), ("B", side_b)):
            if side["source"] == "gemini":
                st.caption(
                    f"Medicine {tag} (**{side['label']}**) comes from the Gemini identification "
                    f"(AI-generated, unverified): {', '.join(side['raw'])}"
                )

        if st.button("Check Interaction", key="run_ddi_btn"):
            with st.spinner("Checking interaction..."):
                result = checker.check_ingredients(
                    side_a["label"], side_a["ing"], side_a["unmatched"],
                    side_b["label"], side_b["ing"], side_b["unmatched"],
                )
            sig = (side_a["label"], tuple(sorted(side_a["ing"])),
                   side_b["label"], tuple(sorted(side_b["ing"])))
            saved = {"sig": sig, "result": result,
                     "explanation": None, "explanation_error": None}
            try:
                with st.spinner("Generating explanation..."):
                    saved["explanation"] = explain(result, side_a["label"], side_b["label"])
            except Exception as exc:
                saved["explanation_error"] = str(exc)
            st.session_state["ddi_saved"] = saved

        saved = st.session_state.get("ddi_saved")
        cur_sig = (side_a["label"], tuple(sorted(side_a["ing"])),
                   side_b["label"], tuple(sorted(side_b["ing"])))
        if saved and saved["sig"] == cur_sig:
            render_ddi_result(saved)
    else:
        st.caption(
            "Select both medicines from the local matches — or identify a medicine "
            "with Gemini when it is not found locally — to run the interaction check."
        )


if st.session_state.screen == "home":
    render_home_screen()
elif st.session_state.screen == "alternatives":
    render_alternatives_screen()
elif st.session_state.screen == "interactions":
    render_interactions_screen()
