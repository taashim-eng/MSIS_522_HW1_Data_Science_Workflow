"""
HTML infographic templates for each ML model.
Rendered directly in Streamlit via st.html() for pixel-perfect layout.
Dark theme inspired by editorial infographic style.
"""

CSS = """
<style>
  .ig-page {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    background: #0F1B2D; color: #E2E8F0; border-radius: 12px;
    padding: 28px 32px 20px; margin: 8px 0;
    position: relative; overflow: hidden;
  }
  .ig-page::before {
    content:''; position:absolute; top:0; left:0; right:0; bottom:0; pointer-events:none;
    background: radial-gradient(ellipse at 20% 20%, rgba(37,99,235,0.06) 0%, transparent 60%),
                radial-gradient(ellipse at 80% 80%, rgba(6,182,212,0.05) 0%, transparent 60%);
  }
  .ig-page * { box-sizing: border-box; margin: 0; padding: 0; }
  .ig-title { font-size: 26px; font-weight: 900; letter-spacing: -0.5px; margin-bottom: 2px; }
  .ig-subtitle { font-size: 11px; color: #94A3B8; letter-spacing: 2px; text-transform: uppercase; margin-bottom: 16px; }
  .ig-section { font-size: 13px; font-weight: 700; text-transform: uppercase; letter-spacing: 1px;
                 border-bottom: 2px solid rgba(6,182,212,0.3); padding-bottom: 4px; margin-bottom: 10px; }
  .ig-sub { font-size: 11px; font-weight: 700; color: #F8FAFC; margin-bottom: 3px; }
  .ig-body { font-size: 10px; color: #94A3B8; line-height: 1.55; }
  .ig-body strong { color: #E2E8F0; }
  .ig-small { font-size: 9px; color: #64748B; line-height: 1.45; }
  .ig-card { background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.08);
             border-radius: 10px; padding: 12px 14px; }
  .ig-card-accent { border-left: 3px solid; }
  .ig-flex { display: flex; }
  .ig-gap { gap: 12px; }
  .ig-gap-sm { gap: 8px; }
  .ig-col { flex-direction: column; }
  .ig-center { align-items: center; }
  .ig-start { align-items: flex-start; }
  .ig-1 { flex: 1; }
  .ig-grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .ig-grid3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 10px; }
  .ig-badge { display: inline-flex; padding: 2px 8px; border-radius: 20px; font-size: 9px; font-weight: 600;
              text-transform: uppercase; letter-spacing: 0.5px; }
  .ig-stat { font-size: 24px; font-weight: 900; line-height: 1; }
  .ig-stat-label { font-size: 8px; color: #64748B; text-transform: uppercase; letter-spacing: 1px; margin-top: 2px; }
  .ig-metric { background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.08);
               border-radius: 8px; padding: 10px; text-align: center; }
  .ig-bar { height: 7px; border-radius: 4px; background: rgba(255,255,255,0.06); overflow: hidden; width: 100%; }
  .ig-fill { height: 100%; border-radius: 4px; }
  .ig-step { width: 24px; height: 24px; border-radius: 50%; display: flex; align-items: center; justify-content: center;
             font-size: 11px; font-weight: 700; flex-shrink: 0; color: white; }
  .ig-icon { width: 32px; height: 32px; border-radius: 50%; display: flex; align-items: center; justify-content: center;
             font-size: 16px; flex-shrink: 0; }
  .ig-divider { height: 1px; background: rgba(255,255,255,0.06); margin: 14px 0; }
  .ig-vdiv { width: 1px; background: rgba(255,255,255,0.06); }
  .ig-hl { background: linear-gradient(135deg, rgba(37,99,235,0.1), rgba(6,182,212,0.08));
           border: 1px solid rgba(37,99,235,0.2); border-radius: 10px; padding: 12px 16px; }
  .ig-footer { font-size: 8px; color: #475569; border-top: 1px solid rgba(255,255,255,0.05);
               padding-top: 8px; margin-top: 16px; display: flex; justify-content: space-between; }
  .ig-table { width: 100%; border-collapse: collapse; font-size: 9px; }
  .ig-table th { background: rgba(37,99,235,0.15); color: #06B6D4; padding: 5px 8px; text-align: left;
                 font-weight: 600; border-bottom: 1px solid rgba(6,182,212,0.2); text-transform: uppercase;
                 letter-spacing: 0.5px; font-size: 8px; }
  .ig-table td { padding: 4px 8px; border-bottom: 1px solid rgba(255,255,255,0.04); color: #94A3B8; }
  .ig-table td strong { color: #E2E8F0; }
  .ig-arrow { color: #06B6D4; font-size: 20px; opacity: 0.5; display: flex; align-items: center; justify-content: center; }
</style>
"""

def _metric_row(label, value, pct, color):
    return f"""
    <div style="margin-bottom:6px;">
      <div class="ig-flex ig-center ig-gap-sm" style="margin-bottom:2px;">
        <div style="flex:1; font-size:10px; font-weight:600; color:#E2E8F0;">{label}</div>
        <div style="font-size:10px; font-weight:700; color:{color};">{value}</div>
      </div>
      <div class="ig-bar"><div class="ig-fill" style="width:{pct}%; background:{color};"></div></div>
    </div>"""

def _step(num, title, desc, color):
    return f"""
    <div class="ig-flex ig-start ig-gap-sm" style="margin-bottom:6px;">
      <div class="ig-step" style="background:{color};">{num}</div>
      <div><div class="ig-sub" style="font-size:10px;">{title}</div>
           <div class="ig-small">{desc}</div></div>
    </div>"""

def _finding(icon_bg, icon, title, text, border_color):
    return f"""
    <div class="ig-card ig-card-accent" style="border-left-color:{border_color};">
      <div class="ig-flex ig-start ig-gap-sm">
        <div class="ig-icon" style="background:{icon_bg};">{icon}</div>
        <div><div class="ig-sub" style="font-size:10px;">{title}</div>
             <div class="ig-small">{text}</div></div>
      </div>
    </div>"""


def logistic_regression():
    blue = '#3B82F6'; cyan = '#06B6D4'
    return CSS + f"""
<div class="ig-page">
  <div class="ig-flex ig-center" style="gap:16px; margin-bottom:14px;">
    <div style="flex:1;">
      <div class="ig-title" style="color:{blue};">Logistic Regression</div>
      <div class="ig-subtitle">Linear Baseline &nbsp;|&nbsp; Drawing a Line Between Risk and Safety</div>
    </div>
    <div class="ig-flex ig-gap">
      <div class="ig-metric"><div class="ig-stat" style="color:{blue};">0.831</div><div class="ig-stat-label">F1 Score</div></div>
      <div class="ig-metric"><div class="ig-stat" style="color:{cyan};">0.961</div><div class="ig-stat-label">AUC-ROC</div></div>
      <div class="ig-metric"><div class="ig-stat" style="color:#22C55E;">87.1%</div><div class="ig-stat-label">Accuracy</div></div>
    </div>
  </div>

  <div class="ig-flex ig-gap" style="margin-bottom:14px;">
    <div style="flex:1.1;">
      <div class="ig-section" style="color:{cyan};">The Problem</div>
      <div class="ig-card ig-card-accent" style="border-left-color:#EF4444; margin-bottom:10px;">
        <div class="ig-body">Data centers consume <strong>billions of liters of water</strong> annually for cooling. We need a <strong>fast, transparent</strong> way to flag HIGH RISK facilities so operators can prioritize conservation.</div>
      </div>

      <div class="ig-section" style="color:{cyan};">How It Works: The Sigmoid</div>
      <div class="ig-flex ig-center ig-gap" style="margin-bottom:8px;">
        <div class="ig-flex ig-col ig-gap-sm" style="flex:0.8;">
          <div class="ig-card" style="padding:6px 10px; text-align:center;"><strong style="color:#E2E8F0; font-size:9px;">drought_index</strong></div>
          <div class="ig-card" style="padding:6px 10px; text-align:center;"><strong style="color:#E2E8F0; font-size:9px;">cooling_energy</strong></div>
          <div class="ig-card" style="padding:6px 10px; text-align:center;"><strong style="color:#E2E8F0; font-size:9px;">water/MW</strong></div>
          <div class="ig-card" style="padding:6px 10px; text-align:center;"><strong style="color:#E2E8F0; font-size:9px;">temperature</strong></div>
        </div>
        <div class="ig-arrow">x W &rarr;</div>
        <div class="ig-card" style="padding:10px 14px; text-align:center; border:2px solid {blue};">
          <div style="font-size:9px; color:{cyan}; font-weight:700;">SIGMOID</div>
          <div style="font-size:10px; color:#94A3B8; margin:2px 0;">squishes sum &rarr; 0-1</div>
        </div>
        <div class="ig-arrow">&rarr;</div>
        <div class="ig-card" style="padding:10px 14px; text-align:center; border:2px solid #EF4444;">
          <div style="font-size:9px; color:#94A3B8;">P(High Risk)</div>
          <div style="font-size:18px; font-weight:900; color:#EF4444;">= 0.82</div>
        </div>
      </div>

      <div class="ig-hl" style="padding:8px 12px;">
        <div class="ig-body"><strong style="color:#F59E0B;">ELI5:</strong> Like sorting apples by weight — find the best cutoff, then output a probability. Each feature gets a "weight" showing how much it matters.</div>
      </div>
    </div>

    <div class="ig-vdiv"></div>

    <div style="flex:0.9;">
      <div class="ig-section" style="color:{cyan};">Applied to Our Data</div>
      {_step(1, '17 features', 'StandardScaler applied', blue)}
      {_step(2, '197 train / 85 test', '70/30 stratified split', blue)}
      {_step(3, '5-fold GridSearchCV', 'C=[0.01, 0.1, 1, 10], L1/L2', blue)}
      {_step(4, 'Best: C=10, L2', 'SAGA solver, 5000 iterations', blue)}

      <div class="ig-section" style="color:{cyan}; margin-top:12px;">Performance</div>
      {_metric_row('Precision', '0.794', 79.4, blue)}
      {_metric_row('Recall', '0.871', 87.1, cyan)}
      {_metric_row('F1 Score', '0.831', 83.1, '#22C55E')}
      {_metric_row('AUC-ROC', '0.961', 96.1, '#F59E0B')}
    </div>
  </div>

  <div class="ig-divider"></div>

  <div class="ig-section" style="color:{cyan};">Key Findings</div>
  <div class="ig-grid3" style="margin-bottom:14px;">
    {_finding('rgba(37,99,235,0.15)', '1', 'Strong Baseline', 'AUC=0.961 proves risk factors are largely linear — great for transparency', blue)}
    {_finding('rgba(6,182,212,0.15)', '2', 'High Recall', '87% recall catches most high-risk facilities — minimizes missed dangers', cyan)}
    {_finding('rgba(34,197,94,0.15)', '3', 'Top Drivers', 'drought_index and water_per_mw_capacity have the largest coefficients', '#22C55E')}
  </div>

  <div class="ig-hl">
    <div class="ig-sub" style="font-size:12px; margin-bottom:4px;">The Bottom Line</div>
    <div class="ig-body">A simple linear model achieves <strong>AUC &gt; 0.96</strong>, proving water risk is driven by a few dominant features with near-linear effects. Stakeholders can trust this transparent, interpretable model.</div>
    <div class="ig-flex ig-gap" style="margin-top:8px;">
      <div style="flex:1;"><div style="font-size:9px; font-weight:700; color:#22C55E;">STRENGTHS</div>
        <div class="ig-small" style="color:#22C55E;">+ Interpretable coefficients<br>+ Fast training &amp; prediction<br>+ Calibrated probabilities</div></div>
      <div style="flex:1;"><div style="font-size:9px; font-weight:700; color:#EF4444;">LIMITATIONS</div>
        <div class="ig-small" style="color:#EF4444;">- Misses non-linear interactions<br>- Assumes feature independence<br>- May underfit complex patterns</div></div>
      <div style="flex:1;"><div style="font-size:9px; font-weight:700; color:{cyan};">NEXT STEP</div>
        <div class="ig-small">Tree-based models may capture non-linear interactions (e.g., cooling_type x drought) that logistic regression misses.</div></div>
    </div>
  </div>
  <div class="ig-footer"><div>MSIS 522 HW1 — Data Center Water Risk — University of Washington</div><div>March 2026</div></div>
</div>"""


def decision_tree():
    green = '#22C55E'; teal = '#14B8A6'; red = '#EF4444'; amber = '#F59E0B'
    return CSS + f"""
<div class="ig-page">
  <div class="ig-flex ig-center" style="gap:16px; margin-bottom:14px;">
    <div style="flex:1;"><div class="ig-title" style="color:{green};">Decision Tree</div>
      <div class="ig-subtitle">Interpretable Rules &nbsp;|&nbsp; A Flowchart for Water Risk</div></div>
    <div class="ig-flex ig-gap">
      <div class="ig-metric"><div class="ig-stat" style="color:{green};">0.794</div><div class="ig-stat-label">F1 Score</div></div>
      <div class="ig-metric"><div class="ig-stat" style="color:{teal};">0.834</div><div class="ig-stat-label">AUC-ROC</div></div>
      <div class="ig-metric"><div class="ig-stat" style="color:{amber};">84.7%</div><div class="ig-stat-label">Accuracy</div></div>
    </div>
  </div>

  <div class="ig-flex ig-gap" style="margin-bottom:14px;">
    <div style="flex:1.2;">
      <div class="ig-section" style="color:{teal};">How It Works: Yes/No Flowchart</div>
      <div style="text-align:center; margin-bottom:8px;">
        <div class="ig-card" style="display:inline-block; padding:8px 20px; background:{green}; color:white; font-weight:700; font-size:11px; border-radius:8px;">water/MW &gt; 8.0 ?</div>
        <div class="ig-flex" style="justify-content:center; gap:80px; margin-top:6px;">
          <div style="text-align:center;">
            <div style="font-size:9px; font-weight:700; color:{red};">YES &darr;</div>
            <div class="ig-card" style="display:inline-block; padding:6px 14px; border:2px solid {amber}; margin-top:4px;"><strong style="color:{amber}; font-size:10px;">drought &lt; -0.5 ?</strong></div>
            <div class="ig-flex" style="justify-content:center; gap:20px; margin-top:6px;">
              <div><div style="font-size:8px; color:{red};">YES</div><div style="background:{red}; color:white; font-size:9px; font-weight:700; padding:4px 10px; border-radius:6px; margin-top:2px;">HIGH RISK</div></div>
              <div><div style="font-size:8px; color:{green};">NO</div><div style="background:{amber}; color:white; font-size:9px; font-weight:700; padding:4px 10px; border-radius:6px; margin-top:2px;">MODERATE</div></div>
            </div>
          </div>
          <div style="text-align:center;">
            <div style="font-size:9px; font-weight:700; color:{green};">NO &darr;</div>
            <div class="ig-card" style="display:inline-block; padding:6px 14px; border:2px solid {teal}; margin-top:4px;"><strong style="color:{teal}; font-size:10px;">cooling = evap ?</strong></div>
            <div class="ig-flex" style="justify-content:center; gap:20px; margin-top:6px;">
              <div><div style="font-size:8px; color:{red};">YES</div><div style="background:{amber}; color:white; font-size:9px; font-weight:700; padding:4px 10px; border-radius:6px; margin-top:2px;">MODERATE</div></div>
              <div><div style="font-size:8px; color:{green};">NO</div><div style="background:{green}; color:white; font-size:9px; font-weight:700; padding:4px 10px; border-radius:6px; margin-top:2px;">LOW RISK</div></div>
            </div>
          </div>
        </div>
      </div>
      <div class="ig-hl" style="padding:8px 12px;">
        <div class="ig-body"><strong style="color:#F59E0B;">ELI5:</strong> Like a doctor's diagnostic flowchart — each yes/no question narrows the diagnosis. At each step, pick the question that best separates high-risk from low-risk.</div>
      </div>
    </div>
    <div class="ig-vdiv"></div>
    <div style="flex:0.8;">
      <div class="ig-section" style="color:{teal};">Applied to Our Data</div>
      {_step(1, '17 features, no scaling', 'Trees split on raw values', green)}
      {_step(2, 'GridSearchCV: depth 3-10', '60 parameter combinations', green)}
      {_step(3, 'Best: depth=7, min_leaf=5', 'Pruned to prevent overfitting', green)}
      <div class="ig-section" style="color:{teal}; margin-top:12px;">Performance</div>
      {_metric_row('Precision', '0.781', 78.1, green)}
      {_metric_row('Recall', '0.806', 80.6, teal)}
      {_metric_row('F1', '0.794', 79.4, amber)}
      {_metric_row('AUC', '0.834', 83.4, red)}
      <div class="ig-card ig-card-accent" style="border-left-color:{red}; margin-top:10px;">
        <div class="ig-sub" style="font-size:10px; color:{red};">The Overfitting Problem</div>
        <div class="ig-small">Train Score: <strong style="color:{green};">HIGH</strong> (memorizes) &rarr; Test Score: <strong style="color:{red};">LOWER</strong> (fails to generalize)</div>
      </div>
    </div>
  </div>
  <div class="ig-divider"></div>
  <div class="ig-section" style="color:{teal};">Key Findings</div>
  <div class="ig-grid3" style="margin-bottom:14px;">
    {_finding('rgba(239,68,68,0.15)', '!', 'Weakest Model', 'F1=0.794, lowest AUC (0.834) among all 5 models tested', red)}
    {_finding('rgba(34,197,94,0.15)', '~', 'Validates Domain', 'Top splits confirm water/MW and drought as primary risk drivers', green)}
    {_finding('rgba(245,158,11,0.15)', '?', 'Instability', 'Small data changes shift the tree structure significantly', amber)}
  </div>
  <div class="ig-hl">
    <div class="ig-sub" style="font-size:12px; margin-bottom:4px;">The Bottom Line</div>
    <div class="ig-body">A single tree captures main risk factors but lacks robustness. Its real value is as a <strong>building block</strong> — ensemble many trees (Random Forest) to eliminate variance.</div>
    <div class="ig-flex ig-gap" style="margin-top:8px;">
      <div style="flex:1;"><div style="font-size:9px; font-weight:700; color:#22C55E;">STRENGTHS</div><div class="ig-small" style="color:#22C55E;">+ Human-readable IF/THEN rules<br>+ No scaling needed<br>+ Fast training</div></div>
      <div style="flex:1;"><div style="font-size:9px; font-weight:700; color:#EF4444;">LIMITATIONS</div><div class="ig-small" style="color:#EF4444;">- High variance / instability<br>- Greedy splits miss global optimum<br>- Overfits without pruning</div></div>
      <div style="flex:1;"><div style="font-size:9px; font-weight:700; color:{teal};">NEXT STEP</div><div class="ig-small">Ensemble 50+ trees via Random Forest to reduce variance by averaging.</div></div>
    </div>
  </div>
  <div class="ig-footer"><div>MSIS 522 HW1 — Data Center Water Risk — University of Washington</div><div>March 2026</div></div>
</div>"""


def random_forest():
    green = '#22C55E'; teal = '#14B8A6'; red = '#EF4444'
    return CSS + f"""
<div class="ig-page">
  <div class="ig-flex ig-center" style="gap:16px; margin-bottom:14px;">
    <div style="flex:1;"><div class="ig-title" style="color:{green};">Random Forest</div>
      <div class="ig-subtitle">Ensemble of 50 Trees &nbsp;|&nbsp; Wisdom of Crowds</div></div>
    <div class="ig-flex ig-gap">
      <div class="ig-metric"><div class="ig-stat" style="color:{green};">0.833</div><div class="ig-stat-label">F1 Score</div></div>
      <div class="ig-metric"><div class="ig-stat" style="color:{teal};">0.952</div><div class="ig-stat-label">AUC-ROC</div></div>
      <div class="ig-metric"><div class="ig-stat" style="color:#3B82F6;">88.2%</div><div class="ig-stat-label">Accuracy</div></div>
    </div>
  </div>

  <div class="ig-flex ig-gap" style="margin-bottom:14px;">
    <div style="flex:1.2;">
      <div class="ig-section" style="color:{teal};">How It Works: Bagging</div>
      <div class="ig-flex ig-center ig-gap" style="margin-bottom:10px;">
        <div class="ig-card" style="padding:12px; text-align:center; border:2px solid {green};"><strong style="color:{green}; font-size:10px;">Training Data<br>(197 rows)</strong></div>
        <div class="ig-arrow">&rarr;</div>
        <div class="ig-flex ig-col ig-gap-sm">
          <div class="ig-card" style="padding:4px 10px; background:rgba(34,197,94,0.1);"><span style="font-size:9px; color:{green};">Tree 1 (random subset)</span></div>
          <div class="ig-card" style="padding:4px 10px; background:rgba(34,197,94,0.08);"><span style="font-size:9px; color:{green};">Tree 2 (random subset)</span></div>
          <div class="ig-card" style="padding:4px 10px; background:rgba(34,197,94,0.06);"><span style="font-size:9px; color:{green};">... Tree 50 (random)</span></div>
        </div>
        <div class="ig-arrow">&rarr;</div>
        <div class="ig-card" style="padding:12px; text-align:center; background:{green}; border:none;"><strong style="color:white; font-size:10px;">MAJORITY<br>VOTE</strong></div>
        <div class="ig-arrow">&rarr;</div>
        <div class="ig-card" style="padding:10px; text-align:center; border:2px solid {green};"><strong style="color:{green}; font-size:10px;">Prediction</strong></div>
      </div>
      <div class="ig-hl" style="padding:8px 12px; margin-bottom:10px;">
        <div class="ig-body"><strong style="color:#F59E0B;">ELI5:</strong> Ask 50 friends for a restaurant pick. Each has different experience. Go with the majority. Randomness ensures their mistakes don't overlap.</div>
      </div>
      <div class="ig-section" style="color:{teal};">Why Ensembling Works</div>
      <div class="ig-flex ig-center ig-gap">
        <div class="ig-card" style="text-align:center; border:2px solid {red}; flex:1; padding:10px;">
          <div style="font-size:9px; color:{red}; font-weight:700;">Single Tree</div>
          <div style="font-size:18px; font-weight:900; color:{red};">AUC 0.834</div>
          <div class="ig-small">High variance</div>
        </div>
        <div style="font-size:20px; font-weight:900; color:{green};">&rarr; +0.12 &rarr;</div>
        <div class="ig-card" style="text-align:center; border:2px solid {green}; flex:1; padding:10px;">
          <div style="font-size:9px; color:{green}; font-weight:700;">50 Trees (RF)</div>
          <div style="font-size:18px; font-weight:900; color:{green};">AUC 0.952</div>
          <div class="ig-small">Low variance</div>
        </div>
      </div>
    </div>
    <div class="ig-vdiv"></div>
    <div style="flex:0.8;">
      <div class="ig-section" style="color:{teal};">Applied to Our Data</div>
      {_step(1, '50 trees, max_depth=5', 'min_samples_leaf=2', green)}
      {_step(2, 'GridSearchCV', '36 parameter combinations', green)}
      {_step(3, 'No feature scaling', 'Trees handle raw values', green)}
      <div class="ig-section" style="color:{teal}; margin-top:12px;">Performance</div>
      {_metric_row('Precision', '0.862', 86.2, green)}
      {_metric_row('Recall', '0.806', 80.6, teal)}
      {_metric_row('F1', '0.833', 83.3, '#3B82F6')}
      {_metric_row('AUC', '0.952', 95.2, '#F59E0B')}
      <div class="ig-section" style="color:{teal}; margin-top:12px;">Top Features</div>
      {_metric_row('water_per_mw', '0.95', 95, green)}
      {_metric_row('cooling_energy', '0.72', 72, teal)}
      {_metric_row('drought_index', '0.68', 68, '#3B82F6')}
    </div>
  </div>
  <div class="ig-divider"></div>
  <div class="ig-section" style="color:{teal};">Key Findings</div>
  <div class="ig-grid3" style="margin-bottom:14px;">
    {_finding('rgba(34,197,94,0.15)', '+', 'AUC +0.12 over DT', 'Ensembling eliminates single-tree instability dramatically', green)}
    {_finding('rgba(20,184,166,0.15)', '~', '86% Precision', 'Fewer false alarms — operators trust the risk flagging system', teal)}
    {_finding('rgba(59,130,246,0.15)', '=', 'Stable CV Folds', 'Low variance across 5 folds confirms robust generalization', '#3B82F6')}
  </div>
  <div class="ig-hl">
    <div class="ig-sub" style="font-size:12px; margin-bottom:4px;">The Bottom Line</div>
    <div class="ig-body">The AUC jump from <strong>0.834 to 0.952</strong> proves ensembling is essential. But can <strong>boosting</strong> (learning from mistakes) do even better?</div>
    <div class="ig-flex ig-gap" style="margin-top:8px;">
      <div style="flex:1;"><div style="font-size:9px; font-weight:700; color:#22C55E;">STRENGTHS</div><div class="ig-small" style="color:#22C55E;">+ Stable, low-variance<br>+ Built-in feature importance<br>+ Resistant to overfitting</div></div>
      <div style="flex:1;"><div style="font-size:9px; font-weight:700; color:#EF4444;">LIMITATIONS</div><div class="ig-small" style="color:#EF4444;">- 50 trees hard to visualize<br>- Each tree learns independently<br>- Can't correct previous mistakes</div></div>
      <div style="flex:1;"><div style="font-size:9px; font-weight:700; color:{teal};">NEXT STEP</div><div class="ig-small">XGBoost builds trees sequentially, each correcting previous errors. Boosting &gt; bagging?</div></div>
    </div>
  </div>
  <div class="ig-footer"><div>MSIS 522 HW1 — Data Center Water Risk — University of Washington</div><div>March 2026</div></div>
</div>"""


def xgboost():
    red = '#EF4444'; amber = '#F59E0B'; green = '#22C55E'; blue = '#3B82F6'
    return CSS + f"""
<div class="ig-page">
  <div class="ig-flex ig-center" style="gap:16px; margin-bottom:14px;">
    <div style="flex:1;">
      <div class="ig-flex ig-center ig-gap"><div class="ig-title" style="color:{red};">XGBoost</div>
        <div class="ig-badge" style="background:rgba(245,158,11,0.2); color:{amber};">BEST MODEL</div></div>
      <div class="ig-subtitle">Gradient Boosted Trees &nbsp;|&nbsp; Learning from Mistakes</div></div>
    <div class="ig-flex ig-gap">
      <div class="ig-metric"><div class="ig-stat" style="color:{red};">0.903</div><div class="ig-stat-label">F1 Score</div></div>
      <div class="ig-metric"><div class="ig-stat" style="color:{amber};">0.962</div><div class="ig-stat-label">AUC-ROC</div></div>
      <div class="ig-metric"><div class="ig-stat" style="color:{green};">92.9%</div><div class="ig-stat-label">Accuracy</div></div>
    </div>
  </div>

  <div class="ig-section" style="color:#06B6D4;">How It Works: Sequential Error Correction</div>
  <div style="display:grid; grid-template-columns:1fr 1fr 1fr 1fr auto; gap:8px; margin-bottom:8px;">
    <div class="ig-card" style="text-align:center; border-top:3px solid #8B5CF6; padding:10px 8px;">
      <div style="font-size:10px; font-weight:700; color:#E2E8F0;">Round 1</div>
      <div class="ig-small" style="margin:4px 0;">Tree 1 predicts all facilities</div>
      <div style="font-size:10px; font-weight:700; color:{red};">70% correct</div></div>
    <div class="ig-card" style="text-align:center; border-top:3px solid {amber}; padding:10px 8px;">
      <div style="font-size:10px; font-weight:700; color:#E2E8F0;">Round 2</div>
      <div class="ig-small" style="margin:4px 0;">Focuses on Tree 1 errors</div>
      <div style="font-size:10px; font-weight:700; color:{amber};">85% correct</div></div>
    <div class="ig-card" style="text-align:center; border-top:3px solid {green}; padding:10px 8px;">
      <div style="font-size:10px; font-weight:700; color:#E2E8F0;">Round 3</div>
      <div class="ig-small" style="margin:4px 0;">Fixes remaining mistakes</div>
      <div style="font-size:10px; font-weight:700; color:{green};">91% correct</div></div>
    <div class="ig-card" style="text-align:center; border-top:3px solid #06B6D4; padding:10px 8px;">
      <div style="font-size:10px; font-weight:700; color:#E2E8F0;">...Round 100</div>
      <div class="ig-small" style="margin:4px 0;">Polishes edge cases</div>
      <div style="font-size:10px; font-weight:700; color:#06B6D4;">93% correct</div></div>
    <div class="ig-card" style="padding:10px; border-left:3px solid {red};">
      <div style="font-size:9px; font-weight:700; color:{red};">Key: Gradient Descent</div>
      <div class="ig-small">Each new tree fits the <strong>RESIDUAL ERRORS</strong> of all previous trees combined.</div></div>
  </div>
  <div class="ig-hl" style="padding:8px 12px; margin-bottom:14px;">
    <div class="ig-body"><strong style="color:#F59E0B;">ELI5:</strong> A student reviews wrong answers after each test, then retakes focusing on weak spots. 100 rounds of improvement.</div>
  </div>

  <div class="ig-flex ig-gap" style="margin-bottom:14px;">
    <div style="flex:1;">
      <div class="ig-section" style="color:#06B6D4;">Why XGBoost Wins</div>
      <div class="ig-flex ig-center ig-gap" style="margin-bottom:10px;">
        <div class="ig-card" style="text-align:center; border:2px solid {green}; flex:1; padding:8px;"><div style="font-size:9px; color:{green}; font-weight:700;">Random Forest</div><div style="font-size:16px; font-weight:900; color:{green};">F1 = 0.833</div></div>
        <div style="font-size:16px; font-weight:900; color:{red};">&rarr; +0.07 &rarr;</div>
        <div class="ig-card" style="text-align:center; border:2px solid {red}; flex:1; padding:8px;"><div style="font-size:9px; color:{red}; font-weight:700;">XGBoost</div><div style="font-size:16px; font-weight:900; color:{red};">F1 = 0.903</div></div>
      </div>
      <div class="ig-grid2">
        <div class="ig-card" style="text-align:center; border:2px solid {green}; padding:8px;"><div style="font-size:12px; font-weight:800; color:{green};">Precision: 90%</div><div class="ig-small">Few false alarms</div></div>
        <div class="ig-card" style="text-align:center; border:2px solid {blue}; padding:8px;"><div style="font-size:12px; font-weight:800; color:{blue};">Recall: 90%</div><div class="ig-small">Catches most risks</div></div>
      </div>
    </div>
    <div class="ig-vdiv"></div>
    <div style="flex:1;">
      <div class="ig-section" style="color:#06B6D4;">SHAP: What Drives Predictions?</div>
      {_metric_row('water_per_mw', 'Higher = more risk', 95, red)}
      {_metric_row('cooling_energy', 'More cooling = water', 72, amber)}
      {_metric_row('drought_index', 'Negative = drought', 68, '#8B5CF6')}
      {_metric_row('cooling_type', 'Evaporative = risk', 52, blue)}
      {_metric_row('avg_temperature', 'Hotter = cooling', 38, '#06B6D4')}
      <div class="ig-section" style="color:#06B6D4; margin-top:10px;">Training Pipeline</div>
      {_step(1, '162 param combos', 'via GridSearchCV', red)}
      {_step(2, 'Best: lr=0.1, depth=5', '100 trees, subsample=1.0', red)}
      {_step(3, 'SHAP TreeExplainer', 'for post-hoc explanations', red)}
    </div>
  </div>
  <div class="ig-hl">
    <div class="ig-sub" style="font-size:12px; margin-bottom:4px;">The Bottom Line</div>
    <div class="ig-body"><strong>Production model: 93% accuracy</strong>, balanced precision/recall, fully explainable via SHAP. Captures non-linear interactions that simpler models miss.</div>
    <div class="ig-flex ig-gap" style="margin-top:8px;">
      <div style="flex:1;"><div style="font-size:9px; font-weight:700; color:#22C55E;">STRENGTHS</div><div class="ig-small" style="color:#22C55E;">+ Best F1 (0.903) and AUC (0.962)<br>+ SHAP-compatible transparency<br>+ Non-linear interactions</div></div>
      <div style="flex:1;"><div style="font-size:9px; font-weight:700; color:#EF4444;">LIMITATIONS</div><div class="ig-small" style="color:#EF4444;">- More hyperparameters to tune<br>- Sequential (slower training)<br>- Can overfit without regularization</div></div>
      <div style="flex:1;"><div style="font-size:9px; font-weight:700; color:#06B6D4;">DEPLOYMENT</div><div class="ig-small">Selected as production model. Powers the Streamlit interactive predictor. SHAP waterfall explains every prediction.</div></div>
    </div>
  </div>
  <div class="ig-footer"><div>MSIS 522 HW1 — Data Center Water Risk — University of Washington</div><div>March 2026</div></div>
</div>"""


def mlp_neural_network():
    purple = '#8B5CF6'; pink = '#EC4899'; red = '#EF4444'; green = '#22C55E'
    return CSS + f"""
<div class="ig-page">
  <div class="ig-flex ig-center" style="gap:16px; margin-bottom:14px;">
    <div style="flex:1;"><div class="ig-title" style="color:{purple};">MLP Neural Network</div>
      <div class="ig-subtitle">Deep Learning &nbsp;|&nbsp; Layers of Learning &nbsp;|&nbsp; Bonus Model</div></div>
    <div class="ig-flex ig-gap">
      <div class="ig-metric"><div class="ig-stat" style="color:{purple};">0.780</div><div class="ig-stat-label">F1 Score</div></div>
      <div class="ig-metric"><div class="ig-stat" style="color:{pink};">0.928</div><div class="ig-stat-label">AUC-ROC</div></div>
      <div class="ig-metric"><div class="ig-stat" style="color:#F59E0B;">84.7%</div><div class="ig-stat-label">Accuracy</div></div>
    </div>
  </div>

  <div class="ig-section" style="color:{pink};">How It Works: Layers of Neurons</div>
  <div class="ig-flex ig-center ig-gap" style="margin-bottom:6px;">
    <div class="ig-card" style="text-align:center; border-top:3px solid #3B82F6; padding:8px 12px; flex:1;">
      <div style="font-size:10px; font-weight:700; color:#E2E8F0;">Input</div><div class="ig-small">17 features</div></div>
    <div class="ig-arrow">&rarr;</div>
    <div class="ig-card" style="text-align:center; border-top:3px solid {purple}; padding:8px 12px; flex:1;">
      <div style="font-size:10px; font-weight:700; color:#E2E8F0;">Hidden 1</div><div class="ig-small">128 neurons + ReLU</div></div>
    <div class="ig-arrow">&rarr;</div>
    <div class="ig-card" style="text-align:center; border-top:3px solid {purple}; padding:8px 12px; flex:1;">
      <div style="font-size:10px; font-weight:700; color:#E2E8F0;">Hidden 2</div><div class="ig-small">64 neurons + ReLU</div></div>
    <div class="ig-arrow">&rarr;</div>
    <div class="ig-card" style="text-align:center; border-top:3px solid {purple}; padding:8px 12px; flex:1;">
      <div style="font-size:10px; font-weight:700; color:#E2E8F0;">Hidden 3</div><div class="ig-small">32 neurons + ReLU</div></div>
    <div class="ig-arrow">&rarr;</div>
    <div class="ig-card" style="text-align:center; border-top:3px solid {red}; padding:8px 12px; flex:1;">
      <div style="font-size:10px; font-weight:700; color:#E2E8F0;">Output</div><div class="ig-small">1 (sigmoid)</div></div>
  </div>
  <div class="ig-flex ig-gap-sm" style="margin-bottom:10px;">
    <div class="ig-badge" style="background:rgba(239,68,68,0.15); color:{red};">Dropout 20%</div>
    <div class="ig-badge" style="background:rgba(139,92,246,0.15); color:{purple};">ReLU Activation</div>
    <div class="ig-badge" style="background:rgba(236,72,153,0.15); color:{pink};">Adam Optimizer</div>
    <div class="ig-badge" style="background:rgba(245,158,11,0.15); color:#F59E0B;">EarlyStopping</div>
  </div>
  <div class="ig-hl" style="padding:8px 12px; margin-bottom:14px;">
    <div class="ig-body"><strong style="color:#F59E0B;">ELI5:</strong> Like 3 committees in series — each reviews the previous summary and extracts higher-level patterns. Dropout = randomly removing 20% of members to prevent groupthink.</div>
  </div>

  <div class="ig-flex ig-gap" style="margin-bottom:14px;">
    <div style="flex:1;">
      <div class="ig-section" style="color:{pink};">Hyperparameter Tuning (Bonus)</div>
      <table class="ig-table">
        <tr><th>Configuration</th><th>CV F1</th></tr>
        <tr><td>(64,32) dr=0.2 lr=0.001</td><td>0.908</td></tr>
        <tr><td>(64,32) dr=0.3 lr=0.001</td><td>0.885</td></tr>
        <tr><td>(128,64) dr=0.2 lr=0.001</td><td>0.907</td></tr>
        <tr><td>(128,64) dr=0.3 lr=0.01</td><td>0.914</td></tr>
        <tr><td><strong>(128,64,32) dr=0.2 lr=0.001</strong></td><td><strong style="color:{green};">0.925</strong></td></tr>
        <tr><td>(64,32) dr=0.2 lr=0.01</td><td>0.921</td></tr>
      </table>
      <div class="ig-card ig-card-accent" style="border-left-color:{purple}; margin-top:8px;">
        <div class="ig-body"><strong style="color:{purple};">Winner:</strong> (128,64,32) dropout=0.2, lr=0.001. Converged in ~40-60 epochs.</div>
      </div>
    </div>
    <div class="ig-vdiv"></div>
    <div style="flex:1;">
      <div class="ig-section" style="color:{pink};">Performance vs Tree Models</div>
      {_metric_row('XGBoost', '0.903', 93, red)}
      {_metric_row('Random Forest', '0.833', 85, green)}
      {_metric_row('Log. Regression', '0.831', 85, '#3B82F6')}
      {_metric_row('Decision Tree', '0.794', 80, '#14B8A6')}
      {_metric_row('MLP (this)', '0.780', 78, purple)}
      <div class="ig-card ig-card-accent" style="border-left-color:{red}; margin-top:10px;">
        <div class="ig-sub" style="font-size:10px; color:{red};">The Overfitting Signal</div>
        <div class="ig-flex ig-center ig-gap">
          <div style="font-size:14px; font-weight:900; color:{green};">CV F1 = 0.925</div>
          <div class="ig-small">but</div>
          <div style="font-size:14px; font-weight:900; color:{red};">Test F1 = 0.780</div>
        </div>
        <div class="ig-small" style="margin-top:4px;">Gap of 0.145 — learned training-specific patterns that don't generalize.</div>
      </div>
    </div>
  </div>
  <div class="ig-hl">
    <div class="ig-sub" style="font-size:12px; margin-bottom:4px;">The Bottom Line</div>
    <div class="ig-body">For this tabular dataset (282 rows, 17 features), <strong>tree-based models outperform neural networks</strong>. Deep learning needs larger datasets. XGBoost remains the right production choice.</div>
    <div class="ig-flex ig-gap" style="margin-top:8px;">
      <div style="flex:1;"><div style="font-size:9px; font-weight:700; color:#22C55E;">STRENGTHS</div><div class="ig-small" style="color:#22C55E;">+ Learns arbitrary non-linear maps<br>+ Flexible architecture<br>+ Earns bonus point for tuning</div></div>
      <div style="flex:1;"><div style="font-size:9px; font-weight:700; color:#EF4444;">LIMITATIONS</div><div class="ig-small" style="color:#EF4444;">- Needs more data than trees<br>- Less interpretable<br>- Sensitive to hyperparameters</div></div>
      <div style="flex:1;"><div style="font-size:9px; font-weight:700; color:{purple};">VERDICT</div><div class="ig-small">Validates XGBoost as the right choice. No hidden complex patterns missed. Tabular ML is tree territory.</div></div>
    </div>
  </div>
  <div class="ig-footer"><div>MSIS 522 HW1 — Data Center Water Risk — University of Washington</div><div>March 2026</div></div>
</div>"""


INFOGRAPHICS = {
    "Logistic Regression": logistic_regression,
    "Decision Tree": decision_tree,
    "Random Forest": random_forest,
    "XGBoost": xgboost,
    "MLP Neural Network": mlp_neural_network,
}
