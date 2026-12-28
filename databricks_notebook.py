# Databricks notebook source
# MAGIC %pip install -q -U dspy mlflow rank-bm25 torch litellm
# MAGIC %restart_python

# COMMAND ----------
# Open the Serving page and copy the names of a chat endpoint and an embedding endpoint.
dbutils.widgets.text("model", "databricks-meta-llama-3-3-70b-instruct")
dbutils.widgets.text("embed", "databricks-gte-large-en")

# COMMAND ----------
from run import main

results = main(
    model="databricks/" + dbutils.widgets.get("model"),
    embed="databricks/" + dbutils.widgets.get("embed"),
)

# COMMAND ----------
import pandas as pd

display(pd.DataFrame(results).T.reset_index())
