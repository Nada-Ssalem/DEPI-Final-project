
import streamlit as st
from streamlit_searchbox import st_searchbox

from src.interactions import (
    Checker,
    INTERACTION,
    NONE_FOUND,
    PROCESSED,
)
from src.alternatives import AlternativeFinder
from src import llm
from src.gemini_service import check_interaction_with_gemini, identify_medicine



# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="PharmXAI",
    page_icon="💊",
    layout="centered",
)

st.markdown(
    """
    <style>
        .block-container {
            direction: ltr;
            text-align: left;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# Load data
# --------------------------------------------------

@st.cache_resource(show_spinner="Loading pharmaceutical data...")
def load():
    checker = Checker.load()
    finder = AlternativeFinder(checker.products)

    return checker, finder


if (
    not (PROCESSED / "products.csv").exists()
    or not (PROCESSED / "ddi_clean.csv").exists()
):
    st.error(
        "Processed data files not found. "
        "Please run: python -m src.preparation"
    )
    st.stop()


checker, finder = load()


# --------------------------------------------------
# Navigation
# --------------------------------------------------

if "page" not in st.session_state:
    st.session_state.page = "home"


def back_to_home():
    st.session_state.page = "home"
    st.rerun()


def pick(label: str, key: str):
    def search_medicines(query: str):
        if not query.strip():
            return []
        return checker.search(query, k=8)

    return st_searchbox(
        search_function=search_medicines,
        label=label,
        placeholder="Type a medicine name...",
        key=f"pick_{key}",
        debounce=200,
        clear_on_submit=False,
    )
def gemini_strength_token(item):
    value = item.get("strength_value")
    unit = item.get("strength_unit")

    if value is None or not unit:
        return None

    value = float(value)
    unit = unit.lower().strip().replace(" ", "")

    if value <= 0:
        return None

    if unit in ("mg", "milligram", "milligrams"):
        normalized_value = value
        normalized_unit = "mg"

    elif unit in ("g", "gm", "gram", "grams"):
        normalized_value = value * 1000
        normalized_unit = "mg"

    elif unit in ("mcg", "ug", "μg", "µg"):
        normalized_value = value / 1000
        normalized_unit = "mg"

    elif unit in ("iu", "i.u."):
        normalized_value = value
        normalized_unit = "iu"

    elif unit in ("mg/ml", "mg/5ml"):
        normalized_value = value / 5 if unit == "mg/5ml" else value
        normalized_unit = "mg/ml"

    else:
        return None

    return f"{normalized_unit}:{normalized_value:g}"


def normalize_dosage_form(form):
    if not form:
        return None

    aliases = {
        "tablet": "tablet",
        "tablets": "tablet",
        "capsule": "capsule",
        "capsules": "capsule",
        "syrup": "syrup",
        "suspension": "suspension",
        "solution": "solution",
        "injection": "injection",
        "cream": "cream",
        "ointment": "ointment",
        "gel": "gel",
        "drops": "drops",
        "spray": "spray",
        "inhaler": "inhaler",
        "suppository": "suppository",
    }

    return aliases.get(form.lower().strip())


# ==================================================
# HOME PAGE
# ==================================================

if st.session_state.page == "home":

    st.title("💊 PharmXAI")

    st.markdown(
        """
        ### Your Pharmaceutical Assistant

        Choose one of the services below to get started.
        """
    )

    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.subheader("🛡️ Drug Interaction Checker")

            st.write(
                "Check drug interactions, severity levels, "
                "and therapeutic duplication."
            )

            if st.button(
                "Open Interaction Checker",
                use_container_width=True,
                type="primary",
            ):
                st.session_state.page = "interaction"
                st.rerun()

    with col2:
        with st.container(border=True):
            st.subheader("💊 Cheaper Alternatives")

            st.write(
                "Find cheaper pharmaceutical products "
                "with the same active ingredients."
            )

            if st.button(
                "Find Cheaper Alternatives",
                use_container_width=True,
            ):
                st.session_state.page = "alternatives"
                st.rerun()


# ==================================================
# DRUG INTERACTION PAGE
# ==================================================

elif st.session_state.page == "interaction":

    st.button("← Back to Home", on_click=back_to_home)

    st.title("Drug Interaction Checker")

    st.caption(
        "A supportive clinical assistant tool for Egyptian "
        "pharmaceutical products, not a replacement for "
        "a pharmacist or physician."
    )

    # Ollama settings - Interaction page only
    with st.sidebar:
        st.subheader("AI Explanation Settings")

        use_llm = st.toggle(
            "Enable LLM Plain Explanation (Ollama)",
            value=False,
        )

        model = st.text_input(
            "Model Name",
            llm.DEFAULT_MODEL,
            disabled=not use_llm,
        )

        if use_llm and not llm.ollama_available():
            st.warning(
                "Ollama is not available. "
                "Falling back to template explanation."
            )

    # Drug selection
    col1, col2 = st.columns(2)

    with col1:
        drug_a = pick("First Drug", "interaction_a")

    with col2:
        drug_b = pick("Second Drug", "interaction_b")

    # Check interaction
            # Check interaction
    if st.button(
        "Check Interaction",
        type="primary",
        disabled=not (drug_a and drug_b),
    ):
        res = checker.check(drug_a, drug_b)

        # Gemini fallback for missing/incomplete local results
        gemini_result = None

        if res["status"] != INTERACTION:
            with st.spinner("Gemini is checking for additional interaction evidence..."):
                gemini_result = check_interaction_with_gemini(
                    drug_a,
                    drug_b,
                )

        # Gemini result
        if gemini_result:
            st.subheader("Gemini Interaction Assessment")

            if gemini_result["status"] == "error":
                st.warning(
                    gemini_result.get(
                        "reason",
                        "Gemini request failed."
                    )
                )

            elif gemini_result["status"] == "uncertain":
                st.warning("Gemini could not determine the interaction.")

                if gemini_result.get("reason"):
                    st.write(gemini_result["reason"])

            else:
                st.write(
                    f"**Status:** "
                    f"{gemini_result['status'].replace('_', ' ').title()}"
                )

                st.write(
                    f"**Severity:** {gemini_result['severity'].title()}"
                )

                st.write(
                    f"**Confidence:** {gemini_result['confidence']:.0%}"
                )

                st.markdown("**Summary (English)**")
                st.write(gemini_result["summary_en"])

                st.markdown("**الملخص بالعربية**")
                st.write(gemini_result["summary_ar"])

                st.markdown("**Mechanism (English)**")
                st.write(gemini_result["mechanism_en"])

                st.markdown("**آلية التفاعل**")
                st.write(gemini_result["mechanism_ar"])

                st.markdown("**Recommendation (English)**")
                st.write(gemini_result["recommendation_en"])

                st.markdown("**التوصية**")
                st.write(gemini_result["recommendation_ar"])

            st.caption(
                "AI-generated assessment. It is not a substitute for "
                "professional medical advice or a verified clinical database."
            )

        st.subheader("Interaction Results")

        # Overall result

        if res["status"] == INTERACTION:
            st.error(
                f"⚠️ Drug Interaction Detected | "
                f"تم اكتشاف تفاعل دوائي\n\n"
                f"Maximum Severity: {res['max_level']}"
            )

        elif res["status"] == NONE_FOUND:
            st.info(
                "ℹ️ No interaction was found in our database "
                "for the checked ingredients.\n\n"
                "لم يتم العثور على تفاعل مسجل في قاعدة "
                "البيانات بين المواد الفعالة التي تم فحصها."
            )

            st.warning(
                "This does NOT guarantee that the combination "
                "is safe. Database coverage may be incomplete.\n\n"
                "عدم وجود تفاعل في قاعدة البيانات لا يعني "
                "بالضرورة أن الجمع بين الدواءين آمن."
            )

        else:
            st.warning(
                "Incomplete Interaction Check | "
                "الفحص غير مكتمل\n\n"
                "Some ingredients could not be checked."
            )

        # ------------------------------------------
        # Therapeutic duplication
        # ------------------------------------------

        if res["shared_ingredients"]:
            st.warning(
                "⚠️ Therapeutic Duplication Warning\n\n"
                "Both drugs contain: "
                + ", ".join(res["shared_ingredients"])
                + "\n\n"
                "تحذير: الدواءان يحتويان على مواد فعالة مشتركة."
            )

        # ------------------------------------------
        # Interaction details
        # ------------------------------------------

        if res["interactions"]:

            st.markdown("### Interaction Details")

            for i, item in enumerate(res["interactions"], 1):

                with st.container(border=True):

                    st.markdown(
                        f"#### Interaction {i}"
                    )

                    col1, col2 = st.columns(2)

                    with col1:
                        st.markdown("**Drug 1**")
                        st.write(item["a"])

                    with col2:
                        st.markdown("**Drug 2**")
                        st.write(item["b"])

                    st.divider()

                    st.markdown("**Severity | مستوى الخطورة**")
                    st.warning(item["level_ar"])

                    if item.get("mechanism_ar"):
                        st.markdown(
                            "**Explanation (Arabic)**"
                        )
                        st.write(item["mechanism_ar"])

                    if item.get("mechanism"):
                        st.markdown(
                            "**Explanation (English)**"
                        )
                        st.write(item["mechanism"])

                    with st.expander(
                        "Original Database Description"
                    ):
                        st.write(item["description"])

            # --------------------------------------
            # AI explanation
            # --------------------------------------

            with st.expander(
                "AI Clinical Explanation | "
                "التفسير الطبي",
                expanded=True,
            ):

                with st.spinner(
                    "Generating explanation..."
                ):

                    if use_llm:
                        text = llm.explain(
                            res,
                            drug_a,
                            drug_b,
                            model,
                        )
                    else:
                        text = llm.template_explanation(res)

                    st.markdown(text)

        # ------------------------------------------
        # Unknown ingredients
        # ------------------------------------------

        for name, missing in res["unknown"].items():

            if missing:
                st.caption(
                    f"Missing ingredients for '{name}': "
                    f"{', '.join(missing)}"
                )

# ==================================================
# CHEAPER ALTERNATIVES PAGE
# ==================================================


elif st.session_state.page == "alternatives":

    st.button("← Back to Home", on_click=back_to_home)

    st.title("Cheaper Alternatives")

    st.caption(
        "Search the pharmaceutical database first. "
        "If your medicine is not listed, use Gemini to identify it."
    )

    st.divider()

    # Step 1: Search the local database
        # Step 1: Search using one autocomplete field

    def search_alternatives(query: str):
        if not query.strip():
            return []

        matches = checker.search(query, k=8)

        # Allow the user to use the typed name if no match exists
        if not matches:
            return [query.strip()]

        return matches

    query = st_searchbox(
        search_function=search_alternatives,
        label="Search for a Drug",
        placeholder="Type a medicine name...",
        key="alternative_query",
        debounce=200,
        clear_on_submit=False,
    )

    if query:

        if st.button(
            "Find Cheaper Alternatives",
            key="find_db_alternatives",
        ):

            with st.spinner("Searching for alternatives..."):
                result = finder.find(query)

            if result["alternatives"]:
                st.success(
                    f"Found {len(result['alternatives'])} cheaper alternatives."
                )

                st.table([
                    {
                        "Alternative Drug": item["name"],
                        "Price": item["price"],
                        "Saving %": item["saving_pct"],
                    }
                    for item in result["alternatives"]
                ])

                st.caption(
                    "Results are based on the existing database records."
                )

            else:
                st.info(result["reason"])

    # Step 2: Gemini identification
    with st.expander("Medicine not listed? Identify with Gemini"):

        st.write(
            "Enter the medicine name, upload its package image, "
            "or provide both."
        )

        uploaded_image = st.file_uploader(
            "Upload medicine package image",
            type=["jpg", "jpeg", "png", "webp"],
            key="gemini_medicine_image",
        )

        if st.button("Identify with Gemini", key="identify_medicine"):

            if not query.strip() and uploaded_image is None:
                st.warning(
                    "Please enter a medicine name or upload an image."
                )

            else:
                image_bytes = (
                    uploaded_image.getvalue()
                    if uploaded_image is not None
                    else None
                )

                mime_type = (
                    uploaded_image.type
                    if uploaded_image is not None
                    else None
                )

                with st.spinner("Gemini is identifying the medicine..."):

                    result = identify_medicine(
                        medicine_name=(query or "").strip() or None,
                        image_bytes=image_bytes,
                        mime_type=mime_type,
                    )

                st.session_state["gemini_identification"] = result
                st.session_state["gemini_confirmed"] = False

        # Step 3: Display identification result
        identification = st.session_state.get(
            "gemini_identification"
        )

        if identification:

            if identification.get("status") != "identified":

                st.error(
                    identification.get(
                        "reason",
                        "Gemini could not identify this medicine."
                    )
                )

            else:

                st.subheader("Identification Result")

                st.write(
                    "**Brand name:**",
                    identification.get("brand_name") or "Unknown",
                )

                ingredients = identification.get(
                    "active_ingredients",
                    [],
                )

                st.write("**Active ingredients:**")

                for item in ingredients:
                    strength = gemini_strength_token(item)

                    st.write(
                        f"- {item.get('name', 'Unknown')} — "
                        f"{strength or 'Strength unknown'}"
                    )

                dosage_form = identification.get("dosage_form")

                st.write(
                    "**Dosage form:**",
                    dosage_form or "Unknown",
                )

                if identification.get("reason"):
                    st.caption(identification["reason"])

                st.warning(
                    "Please verify the extracted information against "
                    "the medicine package before continuing."
                )

                confirmed = st.checkbox(
                    "I have reviewed and confirmed these medicine details.",
                    key="gemini_confirmed",
                )

                # Step 4: Search database using confirmed details
                if st.button(
                    "Search Potential Matches",
                    key="search_gemini_matches",
                    disabled=not confirmed,
                ):

                    normalized_ingredients = [
                        item.get("name", "").strip()
                        for item in ingredients
                        if item.get("name")
                    ]

                    strengths = [
                        gemini_strength_token(item)
                        for item in ingredients
                    ]

                    normalized_form = normalize_dosage_form(
                        dosage_form
                    )

                    if not normalized_ingredients:
                        st.error("No active ingredients were identified.")

                    elif len(strengths) != len(ingredients) or any(
                        strength is None for strength in strengths
                    ):
                        st.warning(
                            "The strength information is incomplete or "
                            "unsupported. A reliable database comparison "
                            "cannot be performed."
                        )

                    elif not normalized_form:
                        st.warning(
                            "The dosage form is missing or unsupported. "
                            "A reliable database comparison cannot be performed."
                        )

                    else:

                        with st.spinner(
                            "Searching the local database for potential matches..."
                        ):

                            result = finder.find_by_ingredients(
                                normalized_ingredients,
                                strengths,
                                normalized_form,
                            )

                        if result["alternatives"]:

                            st.success(
                                f"Found {len(result['alternatives'])} "
                                "potential database matches."
                            )

                            st.warning(
                                "These are potential matches, not confirmed "
                                "therapeutic equivalents. The original "
                                "medicine was not found in the database, "
                                "so price savings cannot be calculated."
                            )

                            st.table([
                                {
                                    "Potential Match": item["name"],
                                    "Price": item["price"],
                                    "Strength": ", ".join(item["strength"]),
                                    "Form": item["form"],
                                }
                                for item in result["alternatives"]
                            ])

                        else:
                            st.info(
                                result.get(
                                    "reason",
                                    "No matching products were found."
                                )
                            )
