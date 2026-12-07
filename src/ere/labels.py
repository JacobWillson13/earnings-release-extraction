"""Labels for each earnings release, from the company's next 10-Q or 10-K XBRL.

For a release filed on day D, the label filing is the same company's earliest 10-Q or 10-K
filed within LABEL_WINDOW_DAYS after D whose reporting period ends on or before D (and not more
than LABEL_WINDOW_DAYS before D). Values are the FIRST-REPORTED figures from that filing.

- 10-Q: 3-month (quarter) values for the period ending on the report date; fiscal_period from
  the 10-Q's own fp (Q1, Q2 or Q3).
- 10-K: Q4 = annual value minus the 9-month year-to-date value with the same start date,
  taken from the earliest filing that reported it. Diluted EPS is left null for Q4, because
  annual EPS minus nine-month EPS is not Q4 EPS when share counts change.
"""
from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

LABEL_WINDOW_DAYS = 120

# metric -> concepts in priority order (lower index wins)
CONCEPTS = {
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
                "SalesRevenueGoodsNet", "SalesRevenueServicesNet"],
    "net_income": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"],
    "diluted_eps": ["EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted"],
}
UNITS = {"revenue": "USD", "net_income": "USD", "diluted_eps": "USD/shares"}


def concept_map(spark) -> DataFrame:
    rows = [(metric, concept, i, UNITS[metric])
            for metric, concepts in CONCEPTS.items() for i, concept in enumerate(concepts)]
    return spark.createDataFrame(rows, "metric string, concept string, priority int, unit string")


def build_labels(facts: DataFrame, releases: DataFrame) -> DataFrame:
    """facts: flattened company facts. releases: cik, accession_number, filing_date (string or date)."""
    spark = facts.sparkSession
    cmap = concept_map(spark)
    f = (facts.filter(F.col("taxonomy") == "us-gaap")
              .join(cmap, ["concept", "unit"])
              .select("cik", "metric", "concept", "priority", "period_start", "period_end",
                      "period_type", "value", "accn", "form", "filed", "filing_fp"))

    # Candidate label filings: every 10-Q / 10-K, with its report date = latest period end in it.
    filings = (facts.filter(F.col("form").isin("10-Q", "10-K") & (F.col("taxonomy") == "us-gaap"))
                    .groupBy("cik", "accn", "form", "filed")
                    .agg(F.max("period_end").alias("report_end"), F.first("filing_fp", ignorenulls=True).alias("fp")))

    rel = releases.select("cik", "accession_number", F.to_date("filing_date").alias("rel_date"))
    cand = (rel.join(filings, "cik")
               .filter((F.col("filed") >= F.col("rel_date")) &
                       (F.col("filed") <= F.date_add("rel_date", LABEL_WINDOW_DAYS)) &
                       (F.col("report_end") <= F.col("rel_date")) &
                       (F.col("report_end") >= F.date_sub("rel_date", LABEL_WINDOW_DAYS))))
    w = Window.partitionBy("accession_number").orderBy("filed", "accn")
    chosen = cand.withColumn("rn", F.row_number().over(w)).filter("rn = 1").drop("rn")

    def best(df: DataFrame) -> DataFrame:
        wb = Window.partitionBy("accession_number", "metric").orderBy("priority")
        return df.withColumn("rn", F.row_number().over(wb)).filter("rn = 1").drop("rn")

    # 10-Q: quarter values from the label filing itself.
    q = (chosen.filter(F.col("form") == "10-Q").alias("c")
               .join(f.alias("x"), (F.col("c.cik") == F.col("x.cik")) & (F.col("c.accn") == F.col("x.accn")) &
                     (F.col("x.period_end") == F.col("c.report_end")) & (F.col("x.period_type") == "quarter"))
               .select("c.accession_number", "x.metric", "x.priority", "x.concept", "x.value"))
    q = best(q)

    # 10-K: annual value from the 10-K minus first-reported 9-month YTD with the same start.
    annual = (chosen.filter(F.col("form") == "10-K").alias("c")
                    .join(f.alias("x"), (F.col("c.cik") == F.col("x.cik")) & (F.col("c.accn") == F.col("x.accn")) &
                          (F.col("x.period_end") == F.col("c.report_end")) & (F.col("x.period_type") == "annual") &
                          (F.col("x.metric") != "diluted_eps"))
                    .select("c.accession_number", "c.cik", "x.metric", "x.priority", "x.concept",
                            F.col("x.period_start").alias("fy_start"), F.col("x.value").alias("annual_value")))
    ytd = (f.filter(F.col("period_type") == "ytd_9m")
            .withColumn("rn", F.row_number().over(
                Window.partitionBy("cik", "concept", "period_start", "period_end").orderBy("filed")))
            .filter("rn = 1")
            .select("cik", "concept", F.col("period_start").alias("fy_start"), F.col("value").alias("ytd_value")))
    q4 = (annual.join(ytd, ["cik", "concept", "fy_start"])
                .select("accession_number", "metric", "priority", "concept",
                        (F.col("annual_value") - F.col("ytd_value")).alias("value")))
    q4 = best(q4)

    values = q.unionByName(q4)
    wide = (values.groupBy("accession_number")
                  .pivot("metric", list(CONCEPTS))
                  .agg(F.first("value").alias("value"), F.first("concept").alias("concept")))
    wide = wide.select(
        "accession_number",
        F.col("revenue_value").alias("revenue"), F.col("net_income_value").alias("net_income"),
        F.col("diluted_eps_value").alias("diluted_eps"),
        F.col("revenue_concept"), F.col("net_income_concept"))

    meta = chosen.select(
        "accession_number",
        F.col("accn").alias("label_accn"), F.col("form").alias("label_form"),
        F.col("filed").alias("label_filed"), F.col("report_end").alias("period_end"),
        F.when(F.col("form") == "10-K", F.lit("Q4")).otherwise(F.col("fp")).alias("fiscal_period"))
    return meta.join(wide, "accession_number", "inner")
