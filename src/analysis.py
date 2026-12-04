"""
AI for Inclusive Learning and Empowerment - Pilot Evaluation Data Cleaning & Analysis
Author: Aditya Gupta (National Post Graduate College, Lucknow)
Program: AICW Fellowship (Edunet Foundation, Microsoft, LinkedIn, SAP)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

def clean_and_analyze(raw_path="../data/raw_survey_data.csv",
                      clean_path="../data/cleaned_survey_data.csv",
                      out_dir="../screenshots"):
    os.makedirs(out_dir, exist_ok=True)
    df_raw = pd.read_csv(raw_path)
    print(f"Raw dataset shape: {df_raw.shape}")
    print(f"Duplicate Participant_IDs found: {df_raw.duplicated(subset=['Participant_ID']).sum()}")
    print(f"Missing values found: {int(df_raw.isna().sum().sum())}")

    # Step 1: Remove duplicate Participant_IDs
    df = df_raw.drop_duplicates(subset=["Participant_ID"], keep="first").copy()

    # Step 2: Standardize text columns (strip whitespace & normalize case)
    text_cols = ["Participant_Group", "Location_Type", "Preferred_Language"]
    for col in text_cols:
        df[col] = df[col].astype(str).str.strip()

    lang_map = {"hindi": "Hindi", "hinglish": "Hinglish", "english": "English"}
    df["Preferred_Language"] = df["Preferred_Language"].str.lower().map(lang_map).fillna(df["Preferred_Language"])
    df["Location_Type"] = df["Location_Type"].replace({"near metro station": "Near Metro Station"})

    # Step 3: Impute missing numerical survey scores using column median
    num_cols = [c for c in df.columns if c.startswith(("Pre_", "Post_")) or c == "Workshop_Rating"]
    for col in num_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median()).astype(int)
        else:
            df[col] = df[col].astype(int)

    df.to_csv(clean_path, index=False)
    print(f"Cleaned dataset shape: {df.shape}")

    # Compute KPIs across the 5 project indicators
    indicators = [
        ("AI Awareness", "Pre_AI_Awareness", "Post_AI_Awareness"),
        ("Prompt Writing", "Pre_Prompt_Writing", "Post_Prompt_Writing"),
        ("Practical Usage", "Pre_Practical_Usage", "Post_Practical_Usage"),
        ("Digital Confidence", "Pre_Digital_Confidence", "Post_Digital_Confidence"),
        ("Responsible AI", "Pre_Responsible_AI", "Post_Responsible_AI"),
    ]

    summary_rows = []
    for label, pre_col, post_col in indicators:
        pre_avg = df[pre_col].mean()
        post_avg = df[post_col].mean()
        pct_gain = ((post_avg - pre_avg) / pre_avg) * 100
        summary_rows.append((label, pre_avg, post_avg, pct_gain))

    summary_df = pd.DataFrame(summary_rows, columns=["Indicator", "Pre_Mean", "Post_Mean", "Pct_Improvement"])
    print("\n=== Impact Summary (Scale 1 to 5) ===")
    print(summary_df.to_string(index=False))
    print(f"\nAverage Workshop Rating: {df['Workshop_Rating'].mean():.2f} / 5.00")
    print(f"Participants scoring >=4 post-workshop in Prompt Writing: {(df['Post_Prompt_Writing'] >= 4).mean()*100:.1f}%")
    print(f"Participants preferring Hindi or Hinglish: {df['Preferred_Language'].isin(['Hindi', 'Hinglish']).mean()*100:.1f}%")

    # Chart 1: Pre vs Post Indicator Improvement
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=180)
    x = np.arange(len(summary_df))
    w = 0.35
    b1 = ax.bar(x - w/2, summary_df["Pre_Mean"], w, label="Pre-Training Score (1-5)", color="#94A3B8", edgecolor="#475569", linewidth=0.7)
    b2 = ax.bar(x + w/2, summary_df["Post_Mean"], w, label="Post-Training Score (1-5)", color="#0F4C81", edgecolor="#0A2E52", linewidth=0.7)

    ax.set_ylabel("Average Score (1 = Beginner, 5 = Confident)", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax.set_title("Pilot Evaluation Impact: Pre- vs. Post-AI Literacy Training (n = 50)", fontsize=12.5, fontweight="bold", color="#0F172A", pad=14)
    ax.set_xticks(x)
    ax.set_xticklabels(summary_df["Indicator"], fontsize=9.8, fontweight="bold", color="#1E293B")
    ax.set_ylim(0, 5.8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper left")

    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=9, color="#475569", fontweight="bold")
    for idx, bar in enumerate(b2):
        h = bar.get_height()
        gain = summary_df.loc[idx, "Pct_Improvement"]
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.08, f"{h:.2f}\n(+{gain:.0f}%)", ha="center", va="bottom", fontsize=8.8, color="#0F4C81", fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "03_pre_post_impact_chart.png"), dpi=180)
    plt.close()

    # Chart 2: Target User & Preferred Language Breakdown
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.6), dpi=180)
    grp_counts = df["Participant_Group"].value_counts()
    short_labels = [g.replace(" (Homemakers & Job Seekers)", "\n(Homemakers/Job Seekers)").replace(" (Ages 7-15)", "\n(Ages 7-15)") for g in grp_counts.index]
    colors1 = ["#0F4C81", "#2563EB", "#0EA5E9", "#64748B"]
    bars = ax1.barh(short_labels[::-1], grp_counts.values[::-1], color=colors1[::-1], height=0.58)
    ax1.set_title("Beneficiary Groups Reached (n = 50)", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
    ax1.set_xlabel("Number of Participants", fontsize=9.5, fontweight="bold")
    ax1.set_xlim(0, max(grp_counts.values) + 5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    for bar in bars:
        w_val = bar.get_width()
        ax1.text(w_val + 0.4, bar.get_y() + bar.get_height()/2, f"{int(w_val)} ({w_val/len(df)*100:.0f}%)", va="center", fontsize=9.2, fontweight="bold", color="#1E293B")

    lang_counts = df["Preferred_Language"].value_counts()
    colors2 = ["#1D4ED8", "#0284C7", "#94A3B8"]
    wedges, texts, autotexts = ax2.pie(
        lang_counts.values, labels=lang_counts.index, autopct="%1.0f%%",
        startangle=140, colors=colors2, pctdistance=0.72,
        wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2)
    )
    for t in texts:
        t.set_fontsize(10)
        t.set_fontweight("bold")
    for at in autotexts:
        at.set_fontsize(9.5)
        at.set_fontweight("bold")
        at.set_color("white")
    ax2.set_title("Preferred Learning Language", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "04_participant_demographics.png"), dpi=180)
    plt.close()

    return summary_df

if __name__ == "__main__":
    clean_and_analyze("workspace/data/raw_survey_data.csv",
                      "workspace/data/cleaned_survey_data.csv",
                      "workspace/screenshots")
