# Toneline development notes

Toneline uses Sentiment140 to explore historical tweet volume and sentiment. The dashboard supports the full archive and includes a small balanced preview for local exploration.

The warehouse pipeline exports a tweet fact table and dimensions for date, user, topic, and sentiment. The SQL scripts demonstrate roll-up, drill-down, slice, dice, pivot, and cube queries over that schema.

The model benchmark fits TF-IDF within each classifier pipeline so the vectorizers learn only from the training split. Multinomial Naive Bayes and Logistic Regression use the same held-out tweets.
