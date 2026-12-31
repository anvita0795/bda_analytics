from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Retail Insights Hub | Enterprise Analytics",
    page_icon="ðŸ›ï¸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Enterprise Slate & Indigo Theme
PRIMARY = "#4F46E5"
SECONDARY = "#0EA5E9"
WARNING = "#D97706"
SLATE_900 = "#0F172A"
SLATE_600 = "#475569"
BORDER = "#E2E8F0"

st.markdown(
    f"""
    <style>
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    .block-container {{
        padding-top: 3.75rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }}
    [data-testid="stMetric"] {{
        background-color: #FFFFFF;
        border: 1px solid {BORDER};
        border-top: 3px solid {PRIMARY};
        padding: 16px 20px;
        border-radius: 10px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    [data-testid="stMetricLabel"] {{
        color: {SLATE_600};
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }}
    [data-testid="stMetricValue"] {{
        color: {SLATE_900};
        font-size: 1.35rem; white-space: nowrap;
        font-weight: 700;
    }}
    .header-bar {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding-bottom: 1rem;
        margin-bottom: 1.25rem;
        border-bottom: 1px solid {BORDER};
    }}
    .header-title {{
        font-size: 1.35rem; white-space: nowrap;
        font-weight: 700;
        color: {SLATE_900};
        margin: 0;
        letter-spacing: -0.02em;
    }}
    .header-sub {{
        font-size: 0.92rem;
        color: {SLATE_600};
        margin: 0.25rem 0 0 0;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "mapreduce_output.txt"


@st.cache_data
def parse_mapreduce_lines(lines: list[str]) -> tuple[pd.DataFrame, int]:
    """Parse Hadoop MapReduce output lines into a structured DataFrame."""
    records = []
    skipped_lines = 0

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            key, value = stripped.split("\t", 1)
            category, name = key.split("|", 1)
            if not category.strip() or not name.strip():
                skipped_lines += 1
                continue
            records.append({
                "type": category.strip(),
                "name": name.strip(),
                "value": int(value.strip()),
            })
        except ValueError:
            skipped_lines += 1
            continue

    if not records:
        return pd.DataFrame(columns=["type", "name", "value"]), skipped_lines

    return pd.DataFrame(records), skipped_lines


@st.cache_data
def load_mapreduce_data(file_path: Path) -> tuple[pd.DataFrame, int]:
    """Read and parse Hadoop MapReduce output from disk."""
    if not file_path.exists():
        return pd.DataFrame(columns=["type", "name", "value"]), 0

    with file_path.open("r", encoding="utf-8", errors="replace") as file:
        return parse_mapreduce_lines(file.readlines())


def get_data(df: pd.DataFrame, record_type: str) -> pd.DataFrame:
    """Filter parsed MapReduce records by type."""
    if df.empty:
        return pd.DataFrame(columns=["type", "name", "value"])
    return df[df["type"] == record_type].copy()


def prepare_analytics(df: pd.DataFrame, decline_threshold: float = 10.0) -> dict[str, pd.DataFrame]:
    """Compute all analytical DataFrames matching dashboard.py logic."""
    stores = get_data(df, "STORE").sort_values("value", ascending=False)
    stores = stores.rename(columns={"name": "store", "value": "revenue"})

    products_qty = get_data(df, "PRODUCT").rename(
        columns={"name": "product", "value": "quantity"}
    )
    products_rev = get_data(df, "PRODUCT_REVENUE").rename(
        columns={"name": "product", "value": "revenue"}
    )

    if not products_qty.empty and not products_rev.empty:
        products = products_qty[["product", "quantity"]].merge(
            products_rev[["product", "revenue"]],
            on="product",
            how="inner",
        ).sort_values("revenue", ascending=False)
    else:
        products = pd.DataFrame(columns=["product", "quantity", "revenue"])

    categories = get_data(df, "CATEGORY").rename(
        columns={"name": "category", "value": "revenue"}
    ).sort_values("revenue", ascending=False)

    daily = get_data(df, "DAY").rename(
        columns={"name": "date", "value": "revenue"}
    ).sort_values("date")

    if not daily.empty:
        daily["previous_revenue"] = daily["revenue"].shift(1)
        daily["decline_percent"] = (
            (daily["previous_revenue"] - daily["revenue"])
            / daily["previous_revenue"]
            * 100
        )
        alerts = daily[daily["decline_percent"] > decline_threshold].copy()
    else:
        daily["previous_revenue"] = pd.Series(dtype="float64")
        daily["decline_percent"] = pd.Series(dtype="float64")
        alerts = daily.copy()

    hourly = get_data(df, "HOUR").rename(
        columns={"name": "hour", "value": "revenue"}
    )
    if not hourly.empty:
        hourly["hour"] = pd.to_numeric(hourly["hour"], errors="coerce")
        hourly = hourly.dropna(subset=["hour"]).sort_values("hour")
        hourly["hour"] = hourly["hour"].astype(int)

    return {
        "stores": stores,
        "products": products,
        "categories": categories,
        "daily": daily,
        "hourly": hourly,
        "alerts": alerts,
    }


def style_plotly(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply clean, consistent enterprise styling to Plotly figures."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=SLATE_900, size=12),
        margin=dict(l=16, r=16, t=24, b=16),
        xaxis=dict(showgrid=False, linecolor=BORDER),
        yaxis=dict(showgrid=True, gridcolor=BORDER, zeroline=False),
        hoverlabel=dict(bgcolor="#FFFFFF", font_size=12, font_color=SLATE_900),
    )
    return fig


def render_executive_overview(
    analytics: dict[str, pd.DataFrame],
    decline_threshold: float,
) -> None:
    stores = analytics["stores"]
    products = analytics["products"]
    categories = analytics["categories"]
    daily = analytics["daily"]
    alerts = analytics["alerts"]

    total_revenue = int(stores["revenue"].sum()) if not stores.empty else 0

    c1, c2, c3, c4, c5 = st.columns([1.5, 1, 1, 1, 1])
    c1.metric("Total Revenue", f"${total_revenue:,.0f}")
    c2.metric("Active Stores", f"{len(stores):,}")
    c3.metric("Products", f"{len(products):,}")
    c4.metric("Categories", f"{len(categories):,}")
    c5.metric(f"Decline Alerts (>{decline_threshold:.0f}%)", f"{len(alerts):,}")

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    col_left, col_right = st.columns([3, 2])
    with col_left:
        st.subheader("Daily Revenue Trend")
        if daily.empty:
            st.info("No daily sales records available.")
        else:
            fig = px.area(
                daily,
                x="date",
                y="revenue",
                markers=True,
                color_discrete_sequence=[PRIMARY],
                labels={"date": "Date", "revenue": "Revenue ($)"},
            )
            fig.update_traces(fillcolor="rgba(79, 70, 229, 0.10)")
            st.plotly_chart(style_plotly(fig, 360), use_container_width=True, config={"displayModeBar": False})

    with col_right:
        st.subheader("Revenue by Category")
        if categories.empty:
            st.info("No category records available.")
        else:
            fig_cat = px.bar(
                categories.sort_values("revenue", ascending=True),
                x="revenue",
                y="category",
                orientation="h",
                color_discrete_sequence=[SECONDARY],
                labels={"category": "", "revenue": "Revenue ($)"},
                text_auto=".2s",
            )
            st.plotly_chart(style_plotly(fig_cat, 360), use_container_width=True, config={"displayModeBar": False})


def render_store_analytics(analytics: dict[str, pd.DataFrame], top_n: int) -> None:
    stores = analytics["stores"]
    if stores.empty:
        st.info("No store revenue records available.")
        return

    n = min(top_n, len(stores))
    top_stores = stores.head(n)
    bottom_stores = stores.tail(n).sort_values("revenue", ascending=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader(f"Top {n} Stores by Revenue")
        fig_top = px.bar(
            top_stores,
            x="store",
            y="revenue",
            color_discrete_sequence=[PRIMARY],
            labels={"store": "Store", "revenue": "Revenue ($)"},
            text_auto=".2s",
        )
        st.plotly_chart(style_plotly(fig_top, 360), use_container_width=True, config={"displayModeBar": False})

    with col2:
        st.subheader(f"Bottom {n} Stores by Revenue")
        fig_bottom = px.bar(
            bottom_stores,
            x="store",
            y="revenue",
            color_discrete_sequence=[WARNING],
            labels={"store": "Store", "revenue": "Revenue ($)"},
            text_auto=".2s",
        )
        st.plotly_chart(style_plotly(fig_bottom, 360), use_container_width=True, config={"displayModeBar": False})

    st.subheader("Store Performance Directory")
    max_rev = int(stores["revenue"].max()) if not stores.empty else 1
    st.dataframe(
        stores,
        use_container_width=True,
        hide_index=True,
        column_config={
            "store": st.column_config.TextColumn("Store"),
            "revenue": st.column_config.ProgressColumn(
                "Revenue ($)",
                format="$%d",
                min_value=0,
                max_value=max_rev,
            ),
        },
    )


def render_product_analytics(analytics: dict[str, pd.DataFrame], top_n: int) -> None:
    products = analytics["products"]
    if products.empty:
        st.info("No product records available.")
        return

    n = min(top_n, len(products))
    top_products = products.head(n)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader(f"Top {n} Products by Revenue")
        fig_rev = px.bar(
            top_products,
            x="product",
            y="revenue",
            color_discrete_sequence=[PRIMARY],
            labels={"product": "Product", "revenue": "Revenue ($)"},
            text_auto=".2s",
        )
        st.plotly_chart(style_plotly(fig_rev, 360), use_container_width=True, config={"displayModeBar": False})

    with col2:
        st.subheader(f"Top {n} Products by Quantity")
        fig_qty = px.bar(
            top_products.sort_values("quantity", ascending=False),
            x="product",
            y="quantity",
            color_discrete_sequence=[SECONDARY],
            labels={"product": "Product", "quantity": "Units Sold"},
            text_auto=".2s",
        )
        st.plotly_chart(style_plotly(fig_qty, 360), use_container_width=True, config={"displayModeBar": False})

    st.subheader("Product Performance Table")
    st.dataframe(
        products.style.format({"quantity": "{:,.0f}", "revenue": "${:,.0f}"}),
        use_container_width=True,
        hide_index=True,
    )


def render_category_analytics(analytics: dict[str, pd.DataFrame]) -> None:
    categories = analytics["categories"]
    if categories.empty:
        st.info("No category records available.")
        return

    total_cat_rev = categories["revenue"].sum()
    display_cat = categories.copy()
    display_cat["share_percent"] = (
        (display_cat["revenue"] / total_cat_rev * 100) if total_cat_rev else 0.0
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Category Revenue Comparison")
        fig_bar = px.bar(
            categories,
            x="category",
            y="revenue",
            color="category",
            color_discrete_sequence=px.colors.qualitative.Safe,
            labels={"category": "Category", "revenue": "Revenue ($)"},
            text_auto=".2s",
        )
        fig_bar.update_layout(showlegend=False)
        st.plotly_chart(style_plotly(fig_bar, 360), use_container_width=True, config={"displayModeBar": False})

    with col2:
        st.subheader("Revenue Share Distribution")
        fig_pie = px.pie(
            categories,
            names="category",
            values="revenue",
            color_discrete_sequence=px.colors.qualitative.Safe,
            hole=0.5,
        )
        st.plotly_chart(style_plotly(fig_pie, 360), use_container_width=True, config={"displayModeBar": False})

    st.subheader("Category Breakdown")
    st.dataframe(
        display_cat.style.format({"revenue": "${:,.0f}", "share_percent": "{:.2f}%"}),
        use_container_width=True,
        hide_index=True,
    )


def render_time_analytics(analytics: dict[str, pd.DataFrame]) -> None:
    daily = analytics["daily"]
    hourly = analytics["hourly"]

    st.subheader("Daily Sales Performance")
    if daily.empty:
        st.info("No daily sales records available.")
    else:
        fig_daily = px.line(
            daily,
            x="date",
            y="revenue",
            markers=True,
            color_discrete_sequence=[PRIMARY],
            labels={"date": "Date", "revenue": "Revenue ($)"},
        )
        st.plotly_chart(style_plotly(fig_daily, 340), use_container_width=True, config={"displayModeBar": False})

    st.subheader("Hourly Sales Performance (24-Hour Cycle)")
    if hourly.empty:
        st.info("No hourly sales records available.")
    else:
        fig_hourly = px.line(
            hourly,
            x="hour",
            y="revenue",
            markers=True,
            color_discrete_sequence=[SECONDARY],
            labels={"hour": "Hour of Day", "revenue": "Revenue ($)"},
        )
        fig_hourly.update_xaxes(dtick=1)
        st.plotly_chart(style_plotly(fig_hourly, 340), use_container_width=True, config={"displayModeBar": False})


def render_decline_monitoring(
    analytics: dict[str, pd.DataFrame],
    decline_threshold: float,
) -> None:
    daily = analytics["daily"]
    alerts = analytics["alerts"]

    if daily.empty:
        st.info("No daily sales records available for decline monitoring.")
        return

    if alerts.empty:
        st.success(
            f"All clear â€” no day-over-day revenue drop exceeded {decline_threshold:.1f}%."
        )
    else:
        st.warning(f"{len(alerts)} sales decline alert(s) detected (>{decline_threshold:.1f}% drop).")
        st.dataframe(
            alerts[["date", "previous_revenue", "revenue", "decline_percent"]].style.format({
                "previous_revenue": "${:,.0f}",
                "revenue": "${:,.0f}",
                "decline_percent": "{:.2f}%",
            }),
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Day-over-Day Revenue Comparison")
    comparison = daily[["date", "previous_revenue", "revenue", "decline_percent"]].copy()
    st.dataframe(
        comparison.style.format({
            "previous_revenue": "${:,.0f}",
            "revenue": "${:,.0f}",
            "decline_percent": "{:.2f}%",
        }, na_rep="-"),
        use_container_width=True,
        hide_index=True,
    )


def main() -> None:
    st.sidebar.title("Control Panel")
    st.sidebar.caption("Configure data source & analytical thresholds")

    data_source = st.sidebar.radio(
        "Data Source",
        ["Default (mapreduce_output.txt)", "Upload Custom Output (.txt)"],
    )

    uploaded_file = None
    if data_source == "Upload Custom Output (.txt)":
        uploaded_file = st.sidebar.file_uploader(
            "Upload MapReduce Output",
            type=["txt"],
            help="Expected format per line: TYPE|NAME<TAB>INTEGER_VALUE",
        )

    st.sidebar.divider()
    decline_threshold = st.sidebar.slider(
        "Decline Alert Threshold (%)",
        min_value=1.0,
        max_value=50.0,
        value=10.0,
        step=1.0,
    )
    top_n = st.sidebar.slider(
        "Top / Bottom N Items",
        min_value=3,
        max_value=25,
        value=10,
        step=1,
    )

    st.markdown(
        """
        <div class="header-bar">
            <div>
                <p class="header-title">Retail Insights Hub</p>
                <p class="header-sub">Enterprise Big Data Analytics &bull; Hadoop MapReduce Pipeline</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if data_source == "Upload Custom Output (.txt)":
        if uploaded_file is None:
            st.info("Upload a `.txt` MapReduce output file in the Control Panel to begin.")
            return
        try:
            raw_text = uploaded_file.getvalue().decode("utf-8")
        except UnicodeDecodeError:
            st.error("Invalid file encoding. Please upload a UTF-8 encoded `.txt` file.")
            return
        df, skipped_lines = parse_mapreduce_lines(raw_text.splitlines())
    else:
        if not DATA_FILE.exists():
            st.error(
                f"MapReduce output file not found at `{DATA_FILE.name}`. "
                "Ensure `mapreduce_output.txt` is present in the repository root."
            )
            return
        df, skipped_lines = load_mapreduce_data(DATA_FILE)

    if df.empty:
        st.warning("No valid MapReduce records found. Expected format: `TYPE|NAME<TAB>INTEGER_VALUE`.")
        return

    if skipped_lines > 0:
        st.sidebar.warning(f"Skipped {skipped_lines} malformed line(s) during validation.")

    analytics = prepare_analytics(df, decline_threshold=decline_threshold)

    tabs = st.tabs([
        "Executive Overview",
        "Store Analytics",
        "Product Analytics",
        "Category Analytics",
        "Time-Based Analytics",
        "Decline Monitoring",
    ])

    with tabs[0]:
        render_executive_overview(analytics, decline_threshold=decline_threshold)
    with tabs[1]:
        render_store_analytics(analytics, top_n=top_n)
    with tabs[2]:
        render_product_analytics(analytics, top_n=top_n)
    with tabs[3]:
        render_category_analytics(analytics)
    with tabs[4]:
        render_time_analytics(analytics)
    with tabs[5]:
        render_decline_monitoring(analytics, decline_threshold=decline_threshold)


if __name__ == "__main__":
    main()
