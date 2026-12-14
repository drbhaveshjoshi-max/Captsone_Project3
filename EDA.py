fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Dominant Emotion distribution
sns.countplot(data=train_clean, x=TARGET_COL, order=train_clean[TARGET_COL].value_counts().index,
              palette="viridis", ax=axes[0])
axes[0].set_title("Distribution of Dominant Emotions (Train)")
axes[0].tick_params(axis="x", rotation=30)

# Plot 2: Daily Usage Time vs Dominant Emotion
sns.boxplot(data=train_clean, x=TARGET_COL, y="Daily_Usage_Time (minutes)",
            palette="coolwarm", ax=axes[1])
axes[1].set_title("Daily Usage Time by Dominant Emotion")
axes[1].tick_params(axis="x", rotation=30)

plt.tight_layout()
plt.show()