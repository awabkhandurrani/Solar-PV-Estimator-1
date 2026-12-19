import json
import math
import re
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from groq import Groq

from prompts import CITIES, SYSTEM_PROMPT

st.set_page_config(page_title="Pakistan Solar PV Estimator", page_icon="☀️", layout="wide")


def get_groq_client(manual_key: str = "") -> Groq | None:
    api_key = manual_key.strip() or st.secrets.get("GROQ_API_KEY", "")
    if not api_key:
        return None
    return Groq(api_key=api_key)


def extract_json_object(text: str) -> dict:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def build_sun_path_df(lat_deg: float, obstruction_deg: float) -> pd.DataFrame:
    declinations = {
        "Summer Solstice (Jun 21)": 23.44,
        "Equinox (Mar/Sep 21)": 0.0,
        "Winter Solstice (Dec 21)": -23.44,
    }
    lat = math.radians(lat_deg)
    rows = []
    for label, decl_deg in declinations.items():
        dec = math.radians(decl_deg)
        for hour in np.linspace(5, 19, 57):
            ha = math.radians((hour - 12.0) * 15.0)
            sin_alt = math.sin(lat) * math.sin(dec) + math.cos(lat) * math.cos(dec) * math.cos(ha)
            alt = math.degrees(math.asin(max(-1.0, min(1.0, sin_alt))))
            if alt <= 0:
                continue
            cos_az = (math.sin(dec) - math.sin(lat) * sin_alt) / (
                max(1e-6, math.cos(lat) * math.cos(math.asin(max(-1.0, min(1.0, sin_alt)))))
            )
            az = math.degrees(math.acos(max(-1.0, min(1.0, cos_az))))
            if hour > 12:
                az = 360.0 - az
            rows.append({
                "Day": label,
                "Hour": round(float(hour), 1),
                "Azimuth": round(az, 1),
                "Elevation": round(alt, 1),
                "Shaded": alt < obstruction_deg,
            })
    return pd.DataFrame(rows)


def main() -> None:
    st.title("☀️ Pakistan Solar PV System Estimator")
    st.caption("Residential, Commercial & Industrial • On-Grid, Hybrid & Off-Grid • Groq + Plotly")

    with st.sidebar:
        st.header("1. API Key (Free Tier)")
        manual_key = st.text_input(
            "Groq API Key (if not set in Secrets)",
            type="password",
            placeholder="gsk_...",
        )

        st.header("2. Site & System")
        sector = st.selectbox("Sector", ["Residential", "Commercial", "Industrial"])
        topology = st.selectbox("System Type", ["On-Grid", "Hybrid", "Off-Grid"])
        city = st.selectbox("City", list(CITIES.keys()))
        city_meta = CITIES[city]

        monthly_kwh = st.number_input("Monthly Consumption (kWh)", min_value=100, max_value=500000, value=1200, step=100)
        sanctioned_load = st.number_input("Sanctioned Load (kW)", min_value=1.0, max_value=2000.0, value=15.0, step=1.0)
        daytime_share = st.slider("Daytime Load Share (%)", 10, 95, 50)
        backup_hours = st.slider(
            "Battery Backup Target (hrs)",
            0,
            24,
            6 if topology != "On-Grid" else 0,
            disabled=(topology == "On-Grid"),
        )
        panel_watts = st.selectbox("Panel Wattage (W)", [585, 615, 645, 700], index=1)
        shading = st.selectbox("Shading Level", ["None", "Light", "Moderate", "Heavy"])
        obstruction_deg = st.slider("Horizon / Parapet Shade Angle (°)", 0, 45, 12)

        st.header("3. Tariff & Net Billing")
        import_tariff = st.number_input("Grid Import Tariff (PKR/kWh)", min_value=15.0, max_value=120.0, value=58.0, step=1.0)
        export_rate = st.number_input("Export Buyback Rate (PKR/kWh)", min_value=1.0, max_value=50.0, value=11.0, step=0.5)

        run_btn = st.button("Generate Estimate", type="primary", use_container_width=True)

    client = get_groq_client(manual_key)
    if not run_btn and "estimate_data" not in st.session_state:
        st.info("Configure your inputs in the sidebar and click **Generate Estimate**.")
        return

    if run_btn:
        if client is None:
            st.error("Add `GROQ_API_KEY` in Streamlit Cloud Secrets or paste it in the sidebar.")
            return

        user_payload = {
            "sector": sector,
            "topology": topology,
            "city": city,
            "latitude": city_meta["lat"],
            "longitude": city_meta["lon"],
            "peak_sun_hours": city_meta["psh"],
            "monthly_kwh": monthly_kwh,
            "sanctioned_load_kw": sanctioned_load,
            "daytime_load_share_pct": daytime_share,
            "backup_hours": backup_hours,
            "preferred_panel_watts": panel_watts,
            "shading_level": shading,
            "obstruction_angle_deg": obstruction_deg,
            "import_tariff_pkr_kwh": import_tariff,
            "export_buyback_pkr_kwh": export_rate,
        }

        with st.spinner("Calculating engineering specs, BOM, and cashflows via Groq..."):
            data = None
            last_err = None
            models_to_try = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]

            for model_name in models_to_try:
                for mode in ("json_object", "text"):
                    try:
                        kwargs = {
                            "model": model_name,
                            "temperature": 0.2,
                            "max_tokens": 4096,
                            "messages": [
                                {"role": "system", "content": SYSTEM_PROMPT},
                                {"role": "user", "content": json.dumps(user_payload)},
                            ],
                        }
                        if mode == "json_object":
                            kwargs["response_format"] = {"type": "json_object"}

                        resp = client.chat.completions.create(**kwargs)
                        raw_content = resp.choices[0].message.content or ""
                        data = extract_json_object(raw_content)
                        break
                    except Exception as exc:
                        last_err = f"{model_name} ({mode}): {exc}"
                if data is not None:
                    break

            if data is None:
                st.error(f"Failed to generate estimate: {last_err}")
                return

            st.session_state["estimate_data"] = data
            st.session_state["estimate_city"] = city
            st.session_state["estimate_monthly_kwh"] = monthly_kwh
            st.session_state["estimate_obstruction"] = obstruction_deg

    data = st.session_state["estimate_data"]
    est_city = st.session_state.get("estimate_city", city)
    est_kwh = st.session_state.get("estimate_monthly_kwh", monthly_kwh)
    est_obs = st.session_state.get("estimate_obstruction", obstruction_deg)

    panels = data.get("solar_panels", {})
    inv = data.get("inverter", {})
    bat = data.get("battery_backup", {})
    gen = data.get("energy_generation", {})
    cost = data.get("cost_estimate", {})
    fin = data.get("financials", {})
    eng = data.get("engineering", {})
    sun = data.get("sun_shading", {})

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Capacity", f"{data.get('system_capacity_kw', 0)} kW")
    c2.metric("Panels", f"{panels.get('count', 0)} × {panels.get('panel_watts', panel_watts)}W")
    c3.metric("Inverter", f"{inv.get('capacity_kw', 0)} kW")
    c4.metric("Battery", f"{bat.get('usable_kwh', 0)} kWh" if bat.get("required") else "None")
    c5.metric("Est. Cost", f"PKR {cost.get('total_pkr', 0):,.0f}")
    c6.metric("Payback", f"{fin.get('payback_years', 0)} yrs")

    tabs = st.tabs([
        "Graphs & Financials",
        "Sun Path & Shading",
        "Engineering Design",
        "BOM & CSV Export",
        "NEPRA Net Billing",
    ])

    with tabs[0]:
        months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        monthly_gen = gen.get("monthly_kwh", [est_kwh] * 12)
        fig_gen = go.Figure()
        fig_gen.add_bar(x=months, y=monthly_gen, name="Generation (kWh)")
        fig_gen.add_scatter(x=months, y=[est_kwh] * 12, mode="lines", name="Consumption (kWh)")
        fig_gen.update_layout(title="Monthly Generation vs. Consumption", barmode="group")
        st.plotly_chart(fig_gen, use_container_width=True)

        col_l, col_r = st.columns(2)
        breakdown = cost.get("breakdown_pkr", {})
        if breakdown:
            fig_pie = go.Figure(data=[go.Pie(labels=list(breakdown.keys()), values=list(breakdown.values()), hole=0.4)])
            fig_pie.update_layout(title="Cost Breakdown (PKR)")
            col_l.plotly_chart(fig_pie, use_container_width=True)

        cf = fin.get("cumulative_cashflow_25yr", [])
        if cf:
            years = list(range(1, len(cf) + 1))
            fig_cf = go.Figure(go.Scatter(x=years, y=cf, mode="lines+markers", name="Cumulative Cashflow (PKR)"))
            fig_cf.add_hline(y=0, line_dash="dash")
            fig_cf.update_layout(
                title=f"25-Year Cumulative Cashflow (Est. ROI: {fin.get('roi_25yr_percent', 0)}%)",
                xaxis_title="Year",
                yaxis_title="PKR",
            )
            col_r.plotly_chart(fig_cf, use_container_width=True)

    with tabs[1]:
        lat = CITIES[est_city]["lat"]
        sun_df = build_sun_path_df(lat, est_obs)
        fig_sun = go.Figure()
        for day, grp in sun_df.groupby("Day"):
            fig_sun.add_trace(go.Scatterpolar(
                r=90 - grp["Elevation"],
                theta=grp["Azimuth"],
                mode="lines+markers",
                name=day,
            ))
        ring_theta = list(range(0, 361, 10))
        fig_sun.add_trace(go.Scatterpolar(
            r=[90 - est_obs] * len(ring_theta),
            theta=ring_theta,
            mode="lines",
            name=f"Shade Limit ({est_obs}° elev)",
            line=dict(dash="dash"),
        ))
        fig_sun.update_layout(
            title=f"Polar Sun-Path Diagram — {est_city} (Center = Zenith, Outer = Horizon)",
            polar=dict(
                radialaxis=dict(range=[0, 90], tickvals=[0, 30, 60, 90], ticktext=["90°", "60°", "30°", "0°"]),
                angularaxis=dict(direction="clockwise", rotation=90),
            ),
        )
        st.plotly_chart(fig_sun, use_container_width=True)

        sc1, sc2, sc3 = st.columns(3)
        sc1.metric("Optimal Tilt", f"{sun.get('optimal_tilt_deg', round(lat))}°")
        sc2.metric("Azimuth", f"{sun.get('azimuth_deg', 180)}° (South)")
        sc3.metric("Min Row Spacing", f"{sun.get('row_spacing_ft', 8)} ft")
        if sun.get("shading_notes"):
            st.write(sun["shading_notes"])

    with tabs[2]:
        st.subheader("Array & Inverter")
        st.write(f"- **Strings / Layout:** {panels.get('strings_config', 'N/A')} | **Roof Area:** {panels.get('roof_area_sqft', 0)} sq. ft.")
        st.write(f"- **Inverter:** {inv.get('phase', 'N/A')} {inv.get('topology', topology)}, {inv.get('mppt_count', 0)} MPPTs, Window: {inv.get('vdc_window', 'N/A')}")
        if bat.get("required"):
            st.write(f"- **Battery Bank:** {bat.get('chemistry')} • {bat.get('module_count')} modules • {bat.get('autonomy_hours')} hrs @ {bat.get('dod_percent')}% DoD")

        st.subheader("DC Cabling")
        st.write(eng.get("dc_cabling", "N/A"))

        st.subheader("Earthing System")
        st.write(eng.get("earthing_system", "N/A"))

        st.subheader("Protection & Distribution")
        st.write(eng.get("protection_and_distribution", "N/A"))

    with tabs[3]:
        bom_df = pd.DataFrame(data.get("bom", []))
        if not bom_df.empty:
            st.dataframe(bom_df, use_container_width=True)
            st.download_button(
                "Download BOM as CSV",
                data=bom_df.to_csv(index=False).encode("utf-8"),
                file_name=f"solar_bom_{est_city.lower()}.csv",
                mime="text/csv",
            )
        else:
            st.info("No BOM items returned.")

    with tabs[4]:
        reqs = eng.get("net_metering_requirements", [])
        if reqs:
            for item in reqs:
                st.markdown(f"- {item}")
        else:
            st.info("No regulatory items returned.")


if __name__ == "__main__":
    main()
