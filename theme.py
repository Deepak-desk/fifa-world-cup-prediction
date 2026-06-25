"""
theme.py — Global Design System for FIFA WC 2026 Prediction Platform.
Centralizes CSS styling, color palettes, and Chart (Plotly) themes to ensure
a professional, clean, and consistent UI/UX across all pages.
"""
import streamlit as st

# ── Color Palette ─────────────────────────────────────────────────────────────
COLORS = {
    "primary": "#007AFF",       # Professional Blue
    "success": "#28CD41",       # Green
    "warning": "#FF9500",       # Orange
    "error": "#FF3B30",         # Red
    "champion": "#FFD700",      # Gold (strictly for championship-related elements)
    "bg_dark": "#0e1117",       # App background
    "bg_surface": "#1e2130",    # Card/Component background
    "text_primary": "#FFFFFF",
    "text_secondary": "#A0A0A5",
    "border": "#2A2E3E",
}

def inject_theme():
    """
    Injects standard CSS into the Streamlit app.
    Call this at the top of every page.
    """
    st.markdown(f"""
    <style>
        /* Typography overrides for a cleaner look */
        html, body, [class*="css"] {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }}
        
        /* Unified Card Component */
        .metric-card {{
            background-color: {COLORS['bg_surface']};
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 16px;
            border: 1px solid {COLORS['border']};
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }}
        .metric-card:hover {{
            transform: translateY(-2px);
            box-shadow: 0 6px 12px rgba(0, 0, 0, 0.15);
        }}
        
        .champion-card {{
            background: linear-gradient(135deg, {COLORS['bg_surface']}, #252b3b);
            border-left: 4px solid {COLORS['champion']};
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 16px;
            box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
        }}
        
        /* Typography Scale */
        .hero-title {{
            font-size: 42px;
            font-weight: 900;
            margin-bottom: 10px;
            line-height: 1.2;
            color: {COLORS['text_primary']};
        }}
        .section-title {{
            font-size: 24px;
            font-weight: 700;
            margin-top: 24px;
            margin-bottom: 16px;
            color: {COLORS['text_primary']};
        }}
        .card-title {{
            font-size: 14px;
            font-weight: 600;
            color: {COLORS['text_secondary']};
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 8px;
        }}
        .card-value {{
            font-size: 32px;
            font-weight: 800;
            color: {COLORS['text_primary']};
        }}
        
        /* Sidebar styling */
        [data-testid="stSidebar"] {{
            border-right: 1px solid {COLORS['border']};
        }}
        
        /* DataFrame tables padding */
        .stDataFrame {{
            border-radius: 8px;
            overflow: hidden;
        }}
        
        /* General breathing room */
        .stMarkdown {{
            margin-bottom: 8px;
        }}
    </style>
    """, unsafe_allow_html=True)


def apply_plotly_theme(fig, height=400):
    """
    Standardize Plotly chart appearance.
    """
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        font=dict(family="-apple-system, BlinkMacSystemFont, sans-serif"),
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            tickfont=dict(color=COLORS['text_secondary']),
            title_font=dict(color=COLORS['text_secondary'], size=13),
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor=COLORS['border'],
            zeroline=False,
            tickfont=dict(color=COLORS['text_secondary']),
            title_font=dict(color=COLORS['text_secondary'], size=13),
        ),
        hoverlabel=dict(
            bgcolor=COLORS['bg_surface'],
            font_size=13,
            font_family="-apple-system, BlinkMacSystemFont, sans-serif",
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color=COLORS['text_secondary'])
        )
    )
    return fig


def render_footer():
    """
    Professional footer for the bottom of pages.
    """
    st.markdown("---")
    st.markdown(f"""
    <div style="text-align:center; padding: 20px 0; color:{COLORS['text_secondary']}; font-size: 13px;">
        <div style="margin-bottom:8px;">
            <strong>FIFA World Cup 2026 Analytics Platform</strong> v1.0
        </div>
        <div>
            Built with Python & Streamlit • Model: XGBoost + Monte Carlo Simulation
        </div>
        <div style="margin-top:8px;">
            <a href="https://github.com" style="color:{COLORS['primary']}; text-decoration:none;">View on GitHub</a>
        </div>
    </div>
    """, unsafe_allow_html=True)
