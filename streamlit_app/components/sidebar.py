"""Sidebar brand and navigation."""

import streamlit as st


# Brand name and page navigation
def render_sidebar():
    """Draw the sidebar and return the selected page."""
    with st.sidebar:
        st.markdown(
            """
            <div class="brand">
                <div class="brand-name">OBEX</div>
                <div class="brand-tag">
                    Seeing Beyond the Scan
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page_options = [
            "Overview",
            "MRI Analysis",
            "About & Limitations",
        ]

        # Page stays the same after refresh
        # Read the page from the URL so a refresh keeps it
        requested_page = st.query_params.get("page", "Overview")
        if requested_page not in page_options:
            requested_page = "Overview"

        # Update the URL when the user switches page
        def _sync_page_to_url():
            st.query_params["page"] = st.session_state["obex_navigation"]

        if "obex_navigation" not in st.session_state:
            st.session_state["obex_navigation"] = requested_page

        page = st.radio(
            "Navigation",
            page_options,
            key="obex_navigation",
            on_change=_sync_page_to_url,
            label_visibility="collapsed",
        )
        if st.query_params.get("page") != page:
            st.query_params["page"] = page

    return page
