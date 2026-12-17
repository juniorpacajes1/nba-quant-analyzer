"""
HTML Report Generation for Backtest Results.

Generates comprehensive, interactive HTML reports with:
- Executive summary
- Calibration curves (reliability diagrams)
- Performance by stat, grade, model, month
- Betting metrics (ROI, Sharpe, Drawdown)
- Statistical test results
- Embedded Plotly charts
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go


def _convert_to_json_serializable(obj: Any) -> Any:
    """Recursively convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, (np.bool_, np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _convert_to_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_convert_to_json_serializable(v) for v in obj]
    if isinstance(obj, pd.Timestamp):
        return str(obj)
    return obj
import plotly.io as pio
from jinja2 import Template

from .metrics import BacktestMetrics
from .calibration import CalibrationAnalyzer
from .walkforward import WalkForwardResults

# Configure plotly for static HTML
pio.templates.default = "plotly_dark"

REPORT_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>NBA Quant Analyzer - Backtest Report</title>
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <style>
        * { box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #0e1117; color: #fafafa;
            margin: 0; padding: 20px; line-height: 1.6;
        }
        .container { max-width: 1400px; margin: 0 auto; }
        h1 { color: #00d4aa; border-bottom: 2px solid #00d4aa; padding-bottom: 10px; }
        h2 { color: #ff6b6b; margin-top: 40px; }
        h3 { color: #4ecdc4; }
        .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 20px; margin: 20px 0; }
        .card {
            background: #1a1f2e; border-radius: 12px; padding: 20px;
            border: 1px solid #2d3748; box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        }
        .metric { font-size: 2rem; font-weight: 700; color: #00d4aa; }
        .metric-label { font-size: 0.85rem; color: #a0aec0; text-transform: uppercase; letter-spacing: 0.05em; }
        .metric.negative { color: #fc8181; }
        .metric.warning { color: #f6e05e; }
        table { width: 100%; border-collapse: collapse; margin: 15px 0; font-size: 0.9rem; }
        th, td { padding: 10px 12px; text-align: left; border-bottom: 1px solid #2d3748; }
        th { background: #1a1f2e; color: #4ecdc4; font-weight: 600; }
        tr:hover { background: #23293a; }
        .badge {
            display: inline-block; padding: 4px 10px; border-radius: 20px;
            font-size: 0.75rem; font-weight: 600; text-transform: uppercase;
        }
        .badge-a { background: #00d4aa22; color: #00d4aa; border: 1px solid #00d4aa; }
        .badge-b { background: #4ecdc422; color: #4ecdc4; border: 1px solid #4ecdc4; }
        .badge-c { background: #f6e05e22; color: #f6e05e; border: 1px solid #f6e05e; }
        .badge-pass { background: #fc818122; color: #fc8181; border: 1px solid #fc8181; }
        .plot-container { width: 100%; margin: 20px 0; }
        .section { margin: 40px 0; }
        .footer { margin-top: 60px; padding-top: 20px; border-top: 1px solid #2d3748; color: #718096; font-size: 0.85rem; }
        .alert { padding: 15px; border-radius: 8px; margin: 15px 0; }
        .alert-success { background: #00d4aa22; border: 1px solid #00d4aa; }
        .alert-warning { background: #f6e05e22; border: 1px solid #f6e05e; }
        .alert-danger { background: #fc818122; border: 1px solid #fc8181; }
        pre { background: #0d1117; padding: 15px; border-radius: 8px; overflow-x: auto; font-size: 0.85rem; }
    </style>
</head>
<body>
    <div class="container">
        <h1>🏀 NBA Quant Analyzer — Backtest Report</h1>
        <p style="color: #a0aec0;">{{ config.season }} | {{ config.n_predictions }} predictions | {{ config.date_range }}</p>

        <!-- EXECUTIVE SUMMARY -->
        <section class="section">
            <h2>📊 Executive Summary</h2>
            <div class="grid">
                <div class="card">
                    <div class="metric-label">Total Predictions</div>
                    <div class="metric">{{ overall.n_predictions }}</div>
                </div>
                <div class="card">
                    <div class="metric-label">Unique Players</div>
                    <div class="metric">{{ overall.n_unique_players }}</div>
                </div>
                <div class="card">
                    <div class="metric-label">Date Range</div>
                    <div class="metric" style="font-size: 1.2rem;">{{ overall.date_range }}</div>
                </div>
                <div class="card">
                    <div class="metric-label">MAE (pts)</div>
                    <div class="metric">{{ "%.2f"|format(overall.mae) }}</div>
                </div>
                <div class="card">
                    <div class="metric-label">RMSE (pts)</div>
                    <div class="metric">{{ "%.2f"|format(overall.rmse) }}</div>
                </div>
                <div class="card">
                    <div class="metric-label">Bias</div>
                    <div class="metric {% if overall.bias > 0.5 %}warning{% elif overall.bias < -0.5 %}negative{% endif %}">{{ "%+.2f"|format(overall.bias) }}</div>
                </div>
                <div class="card">
                    <div class="metric-label">Correlation</div>
                    <div class="metric">{{ "%.3f"|format(overall.correlation) }}</div>
                </div>
                <div class="card">
                    <div class="metric-label">Brier Score (OVER)</div>
                    <div class="metric">{{ "%.4f"|format(overall.brier_over) }}</div>
                </div>
                <div class="card">
                    <div class="metric-label">Hit Rate OVER</div>
                    <div class="metric">{{ "%.1f%%"|format(overall.hit_rate_over * 100) }}</div>
                </div>
            </div>

            {% if overall.betting %}
            <h3>💰 Betting Performance (Simulated @ {{ "%.2f"|format(overall.betting.avg_odds) }})</h3>
            <div class="grid">
                <div class="card">
                    <div class="metric-label">ROI</div>
                    <div class="metric {% if overall.betting.roi_percent < 0 %}negative{% endif %}">{{ "%+.1f%%"|format(overall.betting.roi_percent) }}</div>
                </div>
                <div class="card">
                    <div class="metric-label">Hit Rate</div>
                    <div class="metric">{{ "%.1f%%"|format(overall.betting.hit_rate * 100) }}</div>
                </div>
                <div class="card">
                    <div class="metric-label">Profit (Units)</div>
                    <div class="metric {% if overall.betting.profit_units < 0 %}negative{% endif %}">{{ "%+.2f"|format(overall.betting.profit_units) }}</div>
                </div>
                <div class="card">
                    <div class="metric-label">Sharpe Ratio</div>
                    <div class="metric">{{ "%.2f"|format(overall.betting.sharpe_ratio) }}</div>
                </div>
                <div class="card">
                    <div class="metric-label">Max Drawdown</div>
                    <div class="metric negative">{{ "%.1f%%"|format(overall.betting.max_drawdown_pct) }}</div>
                </div>
                <div class="card">
                    <div class="metric-label">Kelly ROI</div>
                    <div class="metric {% if overall.betting.kelly_roi < 0 %}negative{% endif %}">{{ "%+.1f%%"|format(overall.betting.kelly_roi) }}</div>
                </div>
            </div>
            {% endif %}
        </section>

        <!-- BETTING BY PROBABILITY / EDGE THRESHOLD -->
        {% if by_threshold %}
        <section class="section">
            <h2>🎚️ Betting Performance by Confidence Threshold (-110 / 1.91)</h2>
            <p style="color: #a0aec0; font-size: 0.9rem;">
                Compares betting all model picks against filtering to higher-confidence picks (break-even at 1.91 is 52.4%).
                A healthy edge should show Hit Rate and ROI increasing with threshold.
            </p>
            <table>
                <thead>
                    <tr>
                        <th>Threshold</th><th>Bets</th><th>% Lines</th><th>Avg Prob</th>
                        <th>Hit Rate</th><th>ROI</th><th>Profit (U)</th><th>Sharpe</th>
                        <th>Max DD</th><th>Kelly ROI</th><th>EV Gap</th>
                    </tr>
                </thead>
                <tbody>
                    {% for row in by_threshold %}
                    <tr>
                        <td><strong>{{ row.label }}</strong></td>
                        <td>{{ row.n_bets }}</td>
                        <td>{{ "%.1f%%"|format(row.pct_of_lines) }}</td>
                        <td>{{ "%.1f%%"|format(row.avg_pred_prob * 100) }}</td>
                        <td>{{ "%.1f%%"|format(row.hit_rate * 100) }}</td>
                        <td class="{% if row.roi_percent < 0 %}negative{% endif %}">{{ "%+.2f%%"|format(row.roi_percent) }}</td>
                        <td class="{% if row.profit_units < 0 %}negative{% endif %}">{{ "%+.1f"|format(row.profit_units) }}</td>
                        <td>{{ "%.2f"|format(row.sharpe_ratio) }}</td>
                        <td class="negative">{{ "%.1f%%"|format(row.max_drawdown_pct) }}</td>
                        <td class="{% if row.kelly_roi < 0 %}negative{% endif %}">{{ "%+.2f%%"|format(row.kelly_roi) }}</td>
                        <td>{{ "%+.1f%%"|format(row.ev_vs_realized_gap) }}</td>
                    </tr>
                    {% endfor %}
                </tbody>
            </table>

            {% if by_stat_threshold %}
            <h3>By Stat × Confidence Threshold</h3>
            <table>
                <thead>
                    <tr>
                        <th>Stat</th><th>Threshold</th><th>Bets</th><th>% Lines</th>
                        <th>Avg Prob</th><th>Hit Rate</th><th>ROI</th><th>Profit (U)</th><th>Sharpe</th>
                    </tr>
                </thead>
                <tbody>
                    {% for stat, rows in by_stat_threshold.items() %}
                        {% for row in rows %}
                        <tr>
                            <td><strong>{{ stat }}</strong></td>
                            <td>{{ row.label }}</td>
                            <td>{{ row.n_bets }}</td>
                            <td>{{ "%.1f%%"|format(row.pct_of_lines) }}</td>
                            <td>{{ "%.1f%%"|format(row.avg_pred_prob * 100) }}</td>
                            <td>{{ "%.1f%%"|format(row.hit_rate * 100) }}</td>
                            <td class="{% if row.roi_percent < 0 %}negative{% endif %}">{{ "%+.2f%%"|format(row.roi_percent) }}</td>
                            <td class="{% if row.profit_units < 0 %}negative{% endif %}">{{ "%+.1f"|format(row.profit_units) }}</td>
                            <td>{{ "%.2f"|format(row.sharpe_ratio) }}</td>
                        </tr>
                        {% endfor %}
                    {% endfor %}
                </tbody>
            </table>
            {% endif %}
        </section>
        {% endif %}

        <!-- CALIBRATION -->
        <section class="section">
            <h2>🎯 Calibration Analysis</h2>
            <div class="plot-container" id="calibration-all"></div>
            <p style="color: #a0aec0; font-size: 0.9rem;">
                Reliability diagrams show how well predicted probabilities match observed frequencies.
                Points on the diagonal = perfect calibration. ECE (Expected Calibration Error) summarizes deviation.
            </p>
        </section>

        <!-- PER STAT -->
        <section class="section">
            <h2>📈 Performance by Stat</h2>
            {% set has_stat_betting = (by_stat.values() | selectattr('betting') | list | length) > 0 %}
            <table>
                <thead>
                    <tr>
                        <th>Stat</th><th>N</th><th>MAE</th><th>RMSE</th><th>Bias</th><th>Corr</th>
                        <th>Brier</th><th>ECE</th><th>Hit Rate</th>
                        {% if has_stat_betting %}
                        <th>Bets</th><th>Bet Hit</th><th>ROI</th><th>Sharpe</th><th>Max DD</th>
                        {% endif %}
                    </tr>
                </thead>
                <tbody>
                    {% for stat, m in by_stat.items() %}
                    <tr>
                        <td><strong>{{ stat }}</strong></td>
                        <td>{{ m.n_predictions }}</td>
                        <td>{{ "%.2f"|format(m.mae) }}</td>
                        <td>{{ "%.2f"|format(m.rmse) }}</td>
                        <td class="{% if m.bias > 0.5 %}warning{% elif m.bias < -0.5 %}negative{% endif %}">{{ "%+.2f"|format(m.bias) }}</td>
                        <td>{{ "%.3f"|format(m.correlation) }}</td>
                        <td>{{ "%.4f"|format(m.brier_over) }}</td>
                        <td>{{ "%.4f"|format(m.ece_over) }}</td>
                        <td>{{ "%.1f%%"|format((m.hit_rate_over | default(0)) * 100) }}</td>
                        {% if has_stat_betting %}
                            {% if m.betting %}
                            <td>{{ m.betting.n_bets }}</td>
                            <td>{{ "%.1f%%"|format(m.betting.hit_rate * 100) }}</td>
                            <td class="{% if m.betting.roi_percent < 0 %}negative{% endif %}">{{ "%+.1f%%"|format(m.betting.roi_percent) }}</td>
                            <td>{{ "%.2f"|format(m.betting.sharpe_ratio) }}</td>
                            <td class="negative">{{ "%.1f%%"|format(m.betting.max_drawdown_pct) }}</td>
                            {% else %}
                            <td>-</td><td>-</td><td>-</td><td>-</td><td>-</td>
                            {% endif %}
                        {% endif %}
                    </tr>
                    {% endfor %}
                </tbody>
            </table>
        </section>

        <!-- PER GRADE -->
        {% if by_grade %}
        <section class="section">
            <h2>🏆 Performance by Grade</h2>
            <table>
                <thead>
                    <tr><th>Grade</th><th>N</th><th>Hit Rate</th><th>Avg EV</th><th>ROI</th><th>Profit (U)</th><th>ECE</th><th>Brier</th></tr>
                </thead>
                <tbody>
                    {% for grade, m in by_grade.items() %}
                    <tr>
                        <td><span class="badge badge-{{ grade.lower().replace('+','').replace('🔥','').replace('✅','').replace('🟡','').replace('⚪','').replace('⛔','') }}">{{ grade }}</span></td>
                        <td>{{ m.n_picks }}</td>
                        <td>{{ "%.1f%%"|format(m.hit_rate * 100) }}</td>
                        <td>{{ "%+.1f%%"|format(m.avg_ev) }}</td>
                        <td class="{% if m.roi < 0 %}negative{% endif %}">{{ "%+.1f%%"|format(m.roi) }}</td>
                        <td class="{% if m.profit_units < 0 %}negative{% endif %}">{{ "%+.2f"|format(m.profit_units) }}</td>
                        <td>{{ "%.4f"|format(m.calibration_ece) }}</td>
                        <td>{{ "%.4f"|format(m.brier_score) }}</td>
                    </tr>
                    {% endfor %}
                </tbody>
            </table>
        </section>
        {% endif %}

        <!-- MONTHLY -->
        <section class="section">
            <h2>📅 Monthly Performance</h2>
            <div class="plot-container" id="monthly-chart"></div>
            {% if not monthly.empty %}
            <table>
                <thead>
                    <tr><th>Month</th><th>N</th><th>MAE</th><th>RMSE</th><th>Bias</th><th>Brier</th><th>Hit Rate</th><th>ECE</th></tr>
                </thead>
                <tbody>
                    {% for _, row in monthly.iterrows() %}
                    <tr>
                        <td>{{ row.month }}</td>
                        <td>{{ row.n }}</td>
                        <td>{{ "%.2f"|format(row.mae) }}</td>
                        <td>{{ "%.2f"|format(row.rmse) }}</td>
                        <td class="{% if row.bias > 0.5 %}warning{% elif row.bias < -0.5 %}negative{% endif %}">{{ "%+.2f"|format(row.bias) }}</td>
                        <td>{{ "%.4f"|format(row.brier_over) }}</td>
                        <td>{{ "%.1f%%"|format(row.hit_rate_over * 100) }}</td>
                        <td>{{ "%.4f"|format(row.ece_over) }}</td>
                    </tr>
                    {% endfor %}
                </tbody>
            </table>
            {% endif %}
        </section>

        <!-- STATISTICAL TESTS -->
        <section class="section">
            <h2>🔬 Statistical Tests</h2>
            {% for test_name, test in statistical_tests.items() %}
            <div class="card">
                <h3>{{ test_name.replace('_', ' ').title() }}</h3>
                <pre>{{ test | tojson(indent=2) }}</pre>
            </div>
            {% endfor %}
        </section>

        <!-- MODEL COMPARISON -->
        {% if by_model %}
        <section class="section">
            <h2>🤖 Model Comparison</h2>
            <table>
                <thead>
                    <tr><th>Model</th><th>N</th><th>MAE</th><th>RMSE</th><th>Bias</th><th>Brier</th><th>ECE</th></tr>
                </thead>
                <tbody>
                    {% for model, m in by_model.items() %}
                    <tr>
                        <td>{{ model }}</td>
                        <td>{{ m.n }}</td>
                        <td>{{ "%.2f"|format(m.mae) }}</td>
                        <td>{{ "%.2f"|format(m.rmse) }}</td>
                        <td class="{% if m.bias > 0.5 %}warning{% elif m.bias < -0.5 %}negative{% endif %}">{{ "%+.2f"|format(m.bias) }}</td>
                        <td>{{ "%.4f"|format(m.brier_over) }}</td>
                        <td>{{ "%.4f"|format(m.ece_over) }}</td>
                    </tr>
                    {% endfor %}
                </tbody>
            </table>
        </section>
        {% endif %}

        <div class="footer">
            Generated by NBA Quant Analyzer Backtesting Framework<br>
            Report timestamp: {{ timestamp }}
        </div>
    </div>

    <script>
        // Render calibration plot
        var calData = {{ calibration_plot | tojson }};
        Plotly.newPlot('calibration-all', calData.data, calData.layout, {responsive: true});

        // Render monthly plot
        var monthlyData = {{ monthly_plot | tojson }};
        Plotly.newPlot('monthly-chart', monthlyData.data, monthlyData.layout, {responsive: true});
    </script>
</body>
</html>
"""


class BacktestReport:
    """Generate HTML backtest reports."""

    def __init__(self, metrics: BacktestMetrics, calibration: CalibrationAnalyzer, config: dict):
        self.metrics = metrics
        self.calibration = calibration
        self.config = config
        self.template = Template(REPORT_TEMPLATE)

    def generate(
        self,
        output_path: Path,
        title: str = "NBA Quant Analyzer Backtest Report"
    ) -> Path:
        """Generate and save HTML report."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Use converted metrics for template (JSON-serializable), original monthly for template iteration
        m = getattr(self, '_converted_metrics', None)
        if m is not None:
            overall, by_stat, by_grade, by_model, statistical_tests = (
                m["overall"], m["by_stat"], m["by_grade"], m["by_model"], m["statistical_tests"]
            )
            by_threshold = m.get("by_threshold", [])
            by_stat_threshold = m.get("by_stat_threshold", {})
            monthly = self.metrics.monthly  # Keep original DataFrame for template iterrows()
        else:
            overall, by_stat, by_grade, by_model, monthly, statistical_tests = (
                self.metrics.overall, self.metrics.by_stat, self.metrics.by_grade,
                self.metrics.by_model, self.metrics.monthly, self.metrics.statistical_tests
            )
            by_threshold = getattr(self.metrics, "by_threshold", [])
            by_stat_threshold = getattr(self.metrics, "by_stat_threshold", {})

        # Prepare plots
        cal_fig = self.calibration.plot_all_reliability()
        cal_plot = json.loads(pio.to_json(cal_fig))

        monthly_fig = self._create_monthly_plot()
        monthly_plot = json.loads(pio.to_json(monthly_fig))

        # Render template
        html = self.template.render(
            config=self.config,
            overall=overall,
            by_stat=by_stat,
            by_grade=by_grade,
            by_model=by_model,
            monthly=monthly,
            statistical_tests=statistical_tests,
            by_threshold=by_threshold,
            by_stat_threshold=by_stat_threshold,
            calibration_plot=cal_plot,
            monthly_plot=monthly_plot,
            timestamp=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
        )

        output_path.write_text(html, encoding="utf-8")
        print(f"✅ Report saved to {output_path}")
        return output_path

    def _create_monthly_plot(self) -> go.Figure:
        """Create monthly performance chart."""
        df = self.metrics.monthly
        # Handle both DataFrame and list (JSON-serialized)
        if isinstance(df, list):
            if not df:
                fig = go.Figure()
                fig.add_annotation(text="No monthly data", x=0.5, y=0.5, showarrow=False)
                return fig
            df = pd.DataFrame(df)
        elif df.empty:
            fig = go.Figure()
            fig.add_annotation(text="No monthly data", x=0.5, y=0.5, showarrow=False)
            return fig

        fig = go.Figure()

        # MAE
        fig.add_trace(go.Scatter(
            x=df["month"].astype(str),
            y=df["mae"],
            mode="lines+markers",
            name="MAE",
            line=dict(color="#ff6b6b", width=2),
            yaxis="y"
        ))

        # RMSE
        fig.add_trace(go.Scatter(
            x=df["month"].astype(str),
            y=df["rmse"],
            mode="lines+markers",
            name="RMSE",
            line=dict(color="#f6e05e", width=2),
            yaxis="y"
        ))

        # Bias
        fig.add_trace(go.Scatter(
            x=df["month"].astype(str),
            y=df["bias"],
            mode="lines+markers",
            name="Bias",
            line=dict(color="#4ecdc4", width=2, dash="dot"),
            yaxis="y2"
        ))

        # Hit rate
        fig.add_trace(go.Scatter(
            x=df["month"].astype(str),
            y=df["hit_rate_over"] * 100,
            mode="lines+markers",
            name="Hit Rate OVER %",
            line=dict(color="#00d4aa", width=2),
            yaxis="y3"
        ))

        fig.update_layout(
            title="Monthly Performance Trends",
            template="plotly_dark",
            height=500,
            xaxis=dict(title="Month"),
            yaxis=dict(title="MAE / RMSE (pts)", side="left"),
            yaxis2=dict(title="Bias (pts)", overlaying="y", side="right", showgrid=False),
            yaxis3=dict(title="Hit Rate %", overlaying="y", side="right", position=0.95, showgrid=False),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            hovermode="x unified"
        )
        return fig

    @classmethod
    def from_results(
        cls,
        results: WalkForwardResults,
        lines_df: pd.DataFrame = None,
        odds_df: pd.DataFrame = None,
        output_path: Path = Path("backtest_report.html"),
        n_bins: int = 10,
        min_ev_threshold: float = 0.05,
        default_odds: float = 1.91,
        simulate_betting: bool = True,
    ) -> "BacktestReport":
        """Convenience method to generate full report from raw results."""
        from .metrics import MetricsCalculator
        from .calibration import CalibrationAnalyzer

        # Calculate metrics
        calc = MetricsCalculator(results, lines_df, odds_df)
        metrics = calc.compute_all(
            min_ev_threshold=min_ev_threshold,
            default_odds=default_odds,
            simulate_betting=simulate_betting,
        )

        # Calibration analysis
        cal = CalibrationAnalyzer(results, n_bins=n_bins)
        cal.analyze_all()

        # Config for report
        config = {
            "season": results.config.season,
            "n_predictions": len(results.predictions),
            "date_range": f"{pd.Timestamp(results.predictions[0].game_date).date()} to {pd.Timestamp(results.predictions[-1].game_date).date()}",
        }

        # Convert all metrics to JSON-serializable types (keep monthly as DataFrame for template iteration)
        metrics_conv = {
            "overall": _convert_to_json_serializable(metrics.overall),
            "by_stat": {k: _convert_to_json_serializable(v.to_dict()) for k, v in metrics.by_stat.items()},
            "by_grade": {k: _convert_to_json_serializable(v.to_dict()) for k, v in metrics.by_grade.items()},
            "by_model": _convert_to_json_serializable(metrics.by_model),
            "statistical_tests": _convert_to_json_serializable(metrics.statistical_tests),
            "by_threshold": _convert_to_json_serializable(metrics.by_threshold),
            "by_stat_threshold": _convert_to_json_serializable(metrics.by_stat_threshold),
        }

        # Generate report with converted metrics (monthly stays as DataFrame)
        report = cls(metrics, cal, config)
        report._converted_metrics = metrics_conv
        report.generate(output_path)
        return report