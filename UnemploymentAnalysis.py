import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from scipy import stats

INPUT_CSV = "Unemployment in India.csv"
OUTPUT_DIR = "outputs"
COVID_BREAK = pd.to_datetime("2020-03-01")
SEASONAL_PERIOD = 12
ROLL_SHORT = 3
ROLL_LONG = 12

def ensure_output_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)

def infer_columns(df):
    date_col = None
    unemp_col = None
    for col in df.columns:
        low = col.lower()
        if date_col is None and any(k in low for k in ["date", "month", "period", "time"]):
            date_col = col
        if unemp_col is None and any(k in low for k in ["unemploy", "unemployment", "unemployed", "%", "percent", "rate"]):
            unemp_col = col
        if date_col and unemp_col:
            break
    if date_col is None:
        for col in df.columns:
            sample = df[col].astype(str).dropna().head(50).astype(str)
            if sample.str.contains(r"\d{4}").any() and sample.str.contains(r"[a-zA-Z]|-|/").any():
                date_col = col
                break
    if unemp_col is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) == 1:
            unemp_col = numeric_cols[0]
        elif len(numeric_cols) > 1:
            for col in numeric_cols:
                s = df[col].dropna()
                if len(s) > 0 and (s.between(0,100).mean() > 0.7):
                    unemp_col = col
                    break
            if unemp_col is None:
                unemp_col = numeric_cols[0]
    return date_col, unemp_col

def to_numeric_percent(series):
    s = series.astype(str).str.strip()
    s = s.str.replace(r'(?<=\d),(?=\d{1,2}\b)', '.', regex=True)
    s = s.str.replace(',', '', regex=False)
    s = s.str.replace('%', '', regex=False)
    s = s.replace(['', 'nan', 'None', 'none', 'NaN'], np.nan)
    return pd.to_numeric(s, errors='coerce')

def run_analysis(input_csv=INPUT_CSV, output_dir=OUTPUT_DIR):
    ensure_output_dir(output_dir)
    df = pd.read_csv(input_csv, low_memory=False)
    print(f"Loaded {input_csv}: {df.shape[0]} rows, {df.shape[1]} columns")
    date_col, unemp_col = infer_columns(df)
    print("Inferred date column:", date_col)
    print("Inferred unemployment column:", unemp_col)
    df2 = df.copy()

    if date_col is not None:
        df2['date_parsed'] = pd.to_datetime(df2[date_col], dayfirst=True, errors='coerce')

    if ('date_parsed' not in df2.columns) or df2['date_parsed'].isna().all():
        year_col = None
        month_col = None
        for c in df2.columns:
            if c.lower().startswith('year'):
                year_col = c
            if c.lower().startswith('month'):
                month_col = c
        if year_col and month_col:
            try:
                df2['date_parsed'] = pd.to_datetime(df2[year_col].astype(str) + "-" + df2[month_col].astype(str))
            except Exception:
                pass

    if ('date_parsed' not in df2.columns) or df2['date_parsed'].isna().all():
        first_col = df2.columns[0]
        try:
            df2['date_parsed'] = pd.to_datetime(df2[first_col], errors='coerce', dayfirst=True)
        except Exception:
            pass

    if df2['date_parsed'].isna().all():
        print("Warning: couldn't parse real dates; creating synthetic monthly index")
        df2 = df2.reset_index().rename(columns={'index':'generated_index'})
        df2['date_parsed'] = pd.date_range(start='2000-01-01', periods=len(df2), freq='M')

    if unemp_col is not None:
        df2['unemployment_pct'] = to_numeric_percent(df2[unemp_col])
    else:
        found = False
        for c in df2.columns:
            if df2[c].astype(str).str.contains('%').any():
                df2['unemployment_pct'] = to_numeric_percent(df2[c])
                unemp_col = c
                found = True
                break
        if not found:
            numcols = df2.select_dtypes(include=[np.number]).columns.tolist()
            if numcols:
                df2['unemployment_pct'] = df2[numcols[0]]
                unemp_col = numcols[0]
            else:
                raise ValueError("No numeric column found to use as unemployment percentage.")

    df2 = df2.dropna(subset=['date_parsed', 'unemployment_pct']).copy()
    df2 = df2.sort_values('date_parsed').reset_index(drop=True)
    df2['year'] = df2['date_parsed'].dt.year
    df2['month'] = df2['date_parsed'].dt.month
    df2['month_name'] = df2['date_parsed'].dt.month_name()
    df2['rolling_short'] = df2['unemployment_pct'].rolling(window=ROLL_SHORT, min_periods=1).mean()
    df2['rolling_long'] = df2['unemployment_pct'].rolling(window=ROLL_LONG, min_periods=1).mean()

    overall_mean = df2['unemployment_pct'].mean()
    overall_median = df2['unemployment_pct'].median()
    pre_mask = df2['date_parsed'] < COVID_BREAK
    during_mask = (df2['date_parsed'] >= COVID_BREAK) & (df2['date_parsed'] < pd.to_datetime("2022-01-01"))
    post_mask = df2['date_parsed'] >= pd.to_datetime("2022-01-01")

    pre_mean = df2.loc[pre_mask, 'unemployment_pct'].mean() if pre_mask.any() else np.nan
    during_mean = df2.loc[during_mask, 'unemployment_pct'].mean() if during_mask.any() else np.nan
    post_mean = df2.loc[post_mask, 'unemployment_pct'].mean() if post_mask.any() else np.nan

    print("\nSummary statistics:")
    print(f"Overall mean: {overall_mean:.3f}, median: {overall_median:.3f}")
    print(f"Pre-COVID mean (<{COVID_BREAK.date()}): {pre_mean}")
    print(f"During-COVID mean (>= {COVID_BREAK.date()} & < 2022-01-01): {during_mean}")
    print(f"Post-COVID mean (>= 2022-01-01): {post_mean}")

    max_val = df2['unemployment_pct'].max()
    max_date = df2.loc[df2['unemployment_pct'].idxmax(), 'date_parsed'].date()
    print(f"Max value: {max_val} on {max_date}")
    if max_val > 50:
        print("NOTE: Max >50% — verify whether this is survey artifact or subgroup value.")

    cleaned_path = os.path.join(output_dir, "cleaned_unemployment_data.csv")
    df2.to_csv(cleaned_path, index=False)
    print(f"Saved cleaned CSV -> {cleaned_path}")

    sns.set(style="whitegrid")

    plt.figure(figsize=(12,5))
    plt.plot(df2['date_parsed'], df2['unemployment_pct'], marker='o', linestyle='-', linewidth=1, alpha=0.7, label='Unemployment %')
    plt.plot(df2['date_parsed'], df2['rolling_short'], linestyle='--', label=f'{ROLL_SHORT}-month rolling')
    plt.plot(df2['date_parsed'], df2['rolling_long'], linestyle='-.', label=f'{ROLL_LONG}-month rolling')
    plt.axvline(COVID_BREAK, linestyle='--', color='red', label=f'COVID breakpoint ({COVID_BREAK.date()})')
    plt.title('Unemployment % Over Time')
    plt.xlabel('Date')
    plt.ylabel('Unemployment (%)')
    plt.legend()
    plt.tight_layout()
    time_series_path = os.path.join(output_dir, "time_series_unemployment.png")
    plt.savefig(time_series_path, dpi=150)
    plt.close()
    print("Saved time series plot ->", time_series_path)

    plt.figure(figsize=(12,6))
    order = ['January','February','March','April','May','June','July','August','September','October','November','December']
    sns.boxplot(x='month_name', y='unemployment_pct', data=df2, order=order)
    plt.xticks(rotation=45)
    plt.title('Monthly distribution of Unemployment %')
    plt.ylabel('Unemployment (%)')
    plt.xlabel('')
    plt.tight_layout()
    boxplot_path = os.path.join(output_dir, "monthly_boxplot_unemployment.png")
    plt.savefig(boxplot_path, dpi=150)
    plt.close()
    print("Saved monthly boxplot ->", boxplot_path)

    yearly = df2.groupby('year', as_index=False)['unemployment_pct'].mean()
    plt.figure(figsize=(10,4))
    sns.barplot(x='year', y='unemployment_pct', data=yearly)
    plt.title('Average Unemployment % by Year')
    plt.xlabel('Year')
    plt.ylabel('Average Unemployment (%)')
    plt.tight_layout()
    yearly_path = os.path.join(output_dir, "yearly_avg_unemployment.png")
    plt.savefig(yearly_path, dpi=150)
    plt.close()
    print("Saved yearly averages ->", yearly_path)

    try:
        ts = df2.set_index('date_parsed')['unemployment_pct'].asfreq('M')
        ts_interp = ts.interpolate(limit=3)
        decomposed = seasonal_decompose(ts_interp, model='additive', period=SEASONAL_PERIOD, extrapolate_trend='freq')
        fig = decomposed.plot()
        fig.set_size_inches(10,8)
        decomposition_path = os.path.join(output_dir, "seasonal_decomposition.png")
        fig.savefig(decomposition_path, dpi=150)
        plt.close(fig)
        print("Saved seasonal decomposition ->", decomposition_path)
    except Exception as e:
        print("Seasonal decomposition failed:", e)

    pre_vals = df2.loc[pre_mask, 'unemployment_pct'].dropna()
    during_vals = df2.loc[during_mask, 'unemployment_pct'].dropna()
    print(f"\nPre samples: {len(pre_vals)}, During samples: {len(during_vals)}")
    if len(pre_vals) >= 3 and len(during_vals) >= 3:
        tstat, pval = stats.ttest_ind(pre_vals, during_vals, equal_var=False, nan_policy='omit')
        print(f"Two-sample t-test (pre vs during): t = {tstat:.3f}, p = {pval:.4f}")
    else:
        print("Not enough samples to run t-test (need >=3 in each).")

    compare_df = df2.copy()
    compare_df['period'] = pd.cut(compare_df['date_parsed'],
                                  bins=[pd.Timestamp('1900-01-01'), COVID_BREAK, pd.Timestamp('2022-01-01'), pd.Timestamp('2100-01-01')],
                                  labels=['pre', 'during', 'post'])
    plot_df = compare_df[compare_df['period'].isin(['pre', 'during'])]
    if not plot_df.empty:
        plt.figure(figsize=(8,5))
        sns.violinplot(x='period', y='unemployment_pct', data=plot_df)
        sns.boxplot(x='period', y='unemployment_pct', data=plot_df, width=0.2, showcaps=True, boxprops={'facecolor':'none'})
        plt.title('Distribution: Pre vs During COVID (Unemployment %)')
        plt.tight_layout()
        comp_path = os.path.join(output_dir, "pre_during_violin.png")
        plt.savefig(comp_path, dpi=150)
        plt.close()
        print("Saved pre/during comparison plot ->", comp_path)

    seasonality = df2.groupby('month_name')['unemployment_pct'].agg(['count','mean','median','std']).reindex(order).reset_index()
    seasonality_path = os.path.join(output_dir, "monthly_seasonality.csv")
    seasonality.to_csv(seasonality_path, index=False)
    print("Saved monthly seasonality stats ->", seasonality_path)

    summary_lines = [
        f"Overall mean unemployment: {overall_mean:.3f}",
        f"Overall median unemployment: {overall_median:.3f}",
        f"Pre-COVID mean (<{COVID_BREAK.date()}): {pre_mean}",
        f"During-COVID mean: {during_mean}",
        f"Post-COVID mean: {post_mean}",
        f"Max observed: {max_val} on {max_date}",
        f"Cleaned CSV: {cleaned_path}",
        f"Plots: {time_series_path}, {boxplot_path}, {yearly_path}"
    ]
    summary_txt = "\n".join(summary_lines)
    with open(os.path.join(output_dir, "summary.txt"), "w") as f:
        f.write(summary_txt)
    print("Saved summary.txt")
    print("\nAnalysis complete. Check the outputs folder for CSV + charts.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Unemployment analysis script")
    parser.add_argument("--input", "-i", default=INPUT_CSV, help="Input CSV path")
    parser.add_argument("--out", "-o", default=OUTPUT_DIR, help="Output directory")
    args = parser.parse_args()
    run_analysis(input_csv=args.input, output_dir=args.out)
