"""GEOADJUST GNSS workspace: imported baseline vectors only."""
import hashlib, io
import numpy as np
import pandas as pd
import streamlit as st
from workspace_state import saved_uploader, saved_editor, saved_choice, clear_controls
from network_3d import COLS, normalize_baselines, station_names, adjust_3d_network
from gnss_sessions import to_llh, fixed_controls, decimal_table
from gnss_reports import adjustment_artifacts

FINAL_COORD_COLS = [
    "Station", "Status", "X (m)", "Y (m)", "Z (m)",
    "Latitude (deg)", "Longitude (deg)", "Ellipsoidal h (m)",
]

def digest(*things):
    h = hashlib.sha256()
    for t in things:
        if not isinstance(t, bytes):
            t = str(t).encode()
        h.update(len(t).to_bytes(8, "big"))
        h.update(t)
    return h.hexdigest()


def discard_job(sid):
    """Compatibility hook for workspace cleanup; no processing jobs are started."""
    return None


def coordinate_columns():
    return {
        "Latitude": st.column_config.TextColumn("Latitude", help="Degrees minutes seconds, e.g. 1 30 00.00000 N"),
        "Longitude": st.column_config.TextColumn("Longitude", help="Degrees minutes seconds, e.g. 103 30 00.00000 E"),
        "Height": st.column_config.NumberColumn("Ellipsoidal h (m)", format="%.4f"),
    }


def direct_adjustment_downloads(art, key_prefix):
    if not isinstance(art, dict) or "files" not in art:
        st.warning("Report files are unavailable for this cached result. Click 'Run adjustment' again to regenerate.")
        return
    files = art["files"]
    a, b = st.columns(2)
    if "pdf" in files:
        a.download_button(
            "Download PDF report", files["pdf"], "GEOADJUST_3D_adjustment_report.pdf",
            mime="application/pdf", key=key_prefix + "_pdf", use_container_width=True,
        )
    if "csv" in files:
        b.download_button(
            "Download CSV results", files["csv"], "GEOADJUST_3D_results.csv",
            mime="text/csv", key=key_prefix + "_csv", use_container_width=True,
        )
    for kind, message in art.get("errors", {}).items():
        st.warning(f"{kind.upper()} report: {message}")


def imported_baseline_adjustment(df, source_sig, meta, context):
    """One direct adjustment using every imported vector and explicit known controls."""
    if df is None or df.empty:
        return
    st.caption(f"{len(df)} baseline vectors imported · {len(station_names(df))} stations")
    st.dataframe(df, hide_index=True, use_container_width=True)
    st.subheader("Known control coordinates")

    coord_fmt = saved_choice(
        st.radio,
        "Control coordinate format",
        ["Latitude, Longitude, Height", "ECEF X, Y, Z (m)"],
        horizontal=True,
        key="g3_direct_coord_fmt",
    )

    names = station_names(df)
    conf = 0.95
    fixed = {}
    controls = None

    if coord_fmt == "Latitude, Longitude, Height":
        st.caption(
            "Tick each independently known station to hold fixed and enter latitude, longitude "
            "and ellipsoidal height. At least one fixed control is required in every connected component."
        )
        base = pd.DataFrame(
            {"Station": names, "Fixed": False, "Latitude": "", "Longitude": "", "Height": np.nan}
        )
        table = saved_editor(
            st.data_editor,
            base,
            key="g3_direct_controls_llh_" + digest(source_sig)[:16],
            hide_index=True,
            disabled=["Station"],
            use_container_width=True,
            column_config={
                **coordinate_columns(),
                "Fixed": st.column_config.CheckboxColumn("Known / fixed"),
            },
        )
        try:
            controls = decimal_table(table)
            fixed = fixed_controls(controls, df, "Fixed")
        except Exception as exc:
            st.info(str(exc))
    else:
        st.caption(
            "Tick each independently known station to hold fixed and enter Earth-centred "
            "Cartesian X, Y, Z coordinates in metres. At least one fixed control is required "
            "in every connected component."
        )
        base = pd.DataFrame(
            {"Station": names, "Fixed": False, "X (m)": np.nan, "Y (m)": np.nan, "Z (m)": np.nan}
        )
        table = saved_editor(
            st.data_editor,
            base,
            key="g3_direct_controls_xyz_" + digest(source_sig)[:16],
            hide_index=True,
            disabled=["Station"],
            use_container_width=True,
            column_config={
                "Fixed": st.column_config.CheckboxColumn("Known / fixed"),
                "X (m)": st.column_config.NumberColumn("X (m)", format="%.4f"),
                "Y (m)": st.column_config.NumberColumn("Y (m)", format="%.4f"),
                "Z (m)": st.column_config.NumberColumn("Z (m)", format="%.4f"),
            },
        )
        try:
            ctrl_rows = []
            for _, row in table.iterrows():
                stn = str(row["Station"]).strip()
                is_fixed = bool(row["Fixed"])
                x, y, z = row["X (m)"], row["Y (m)"], row["Z (m)"]
                if is_fixed:
                    if not all(pd.notna(v) and np.isfinite(float(v)) for v in (x, y, z)):
                        raise ValueError(f"Enter valid numeric X, Y, Z coordinates for fixed station '{stn}'.")
                    xyz = np.array([float(x), float(y), float(z)], dtype=float)
                    if not (6e6 < np.linalg.norm(xyz) < 7e6):
                        raise ValueError(
                            f"Station '{stn}' XYZ coordinates must be valid Earth-centred metres."
                        )
                    fixed[stn] = xyz
                    lat, lon, h = to_llh(xyz)
                    ctrl_rows.append(
                        {"Station": stn, "Fixed": True, "Latitude": lat, "Longitude": lon, "Height": h}
                    )
                else:
                    ctrl_rows.append(
                        {"Station": stn, "Fixed": False, "Latitude": np.nan, "Longitude": np.nan, "Height": np.nan}
                    )
            if not fixed:
                raise ValueError(f"Each connected component requires at least one fixed station: {', '.join(names)}")
            controls = pd.DataFrame(ctrl_rows)
        except Exception as exc:
            st.info(str(exc))
    sig = digest(source_sig, coord_fmt, table.to_csv(index=False), meta, "direct_import_v3")
    if st.button("Run adjustment", type="primary", key="g3_direct_run", disabled=not fixed):
        try:
            result = adjust_3d_network(df, fixed, conf, include_loops=False)
            art = adjustment_artifacts(
                {**meta, "Confidence": "95%", "Workflow": "All imported baseline vectors"},
                result,
                df,
                controls,
                "Known controls",
                None,
                include_loops=False,
            )
            if not isinstance(art, dict) or "files" not in art:
                raise RuntimeError(
                    "gnss_reports.adjustment_artifacts() did not return a dict containing 'files'."
                )
            st.session_state["g3_adjusted"] = (sig, result, None, art)
            st.success("Adjustment completed.")
        except Exception as exc:
            st.error(f"Adjustment failed: {exc}")

    saved = st.session_state.get("g3_adjusted")
    if saved and saved[0] == sig:
        context["adjustment_shown"] = True
        st.subheader("Adjusted Final Coordinates")
        direct_adjustment_downloads(saved[3], "g3_direct_download")
        st.dataframe(saved[1]["stations"][FINAL_COORD_COLS], hide_index=True, use_container_width=True)


def _render_gnss_workflow(observer="", report_context=None):
    a, b, c = st.columns(3)
    project = a.text_input("Project name", placeholder="e.g. 3D GNSS Control Network", key="g3_project")
    date = b.date_input("Survey date", value=None, key="g3_date")
    frame = c.text_input("Datum (blank = WGS 84)", placeholder="e.g. WGS 84", key="g3_datum") or "WGS 84"
    mode = "Import baseline CSV / Excel"
    meta = {
        "Project": project,
        "Survey date": str(date) if date is not None else "",
        "Observer": observer,
        "Datum": frame,
        "Input method": mode,
    }
    df = None
    source_sig = ""
    st.subheader("1. Import baseline vectors")
    st.caption("dX, dY, dZ = TO minus FROM in metres. Covariance elements in m².")
    template = pd.DataFrame([["A", "B", 100.0, 200.0, 10.0, 0.0001, 0.0, 0.0, 0.0001, 0.0, 0.0001]], columns=COLS)
    st.download_button("Baseline CSV template", template.to_csv(index=False), "baseline_template.csv", key="g3_template")
    f = saved_uploader(st.file_uploader, "Baseline file", type=["csv", "xlsx"], key="g3_baseline")
    header = st.checkbox("File has column headers", True, key="g3_header")
    direction = saved_choice(st.radio, "First columns", ["From, To", "To, From"], horizontal=True, key="g3_direction", disabled=header)
    if f:
        try:
            raw = f.getvalue()
            read = pd.read_excel if f.name.lower().endswith(".xlsx") else pd.read_csv
            imported = read(io.BytesIO(raw), header=0 if header else None, dtype=str)
            df = normalize_baselines(imported, header, direction == "From, To")
            if header and "Session" in imported:
                df["Session"] = imported["Session"].fillna("Imported").astype(str)
            if header and "ID" in imported:
                df["ID"] = imported["ID"].astype(str)
            source_sig = digest(raw, header, direction)
        except Exception as e:
            st.error(str(e))
    imported_baseline_adjustment(df, source_sig, meta, report_context)


def render_gnss(observer=""):
    """Render baseline-only network adjustment and preserve completed adjustment exports."""
    st.header("3D GNSS Network")
    clear_controls("gnss")
    context = {"adjustment_shown": False}
    try:
        _render_gnss_workflow(observer, context)
    finally:
        saved = st.session_state.get("g3_adjusted")
        if saved and not context["adjustment_shown"]:
            _, result, _, art = saved
            st.subheader("Last completed 3D adjustment")
            st.info("Saved result; it may not match the current inputs. Run adjustment again for changed inputs.")
            st.dataframe(result["stations"][FINAL_COORD_COLS], hide_index=True, use_container_width=True)
            direct_adjustment_downloads(art, "g3_saved_download")
